use super::*;

#[test]
fn reduction_refusals_roll_back_completed_tail_and_operand_stages() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    function.blocks[0]
        .statements
        .push(reduction_tail_scale(2.0));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "rollback_reduction",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    // A wrong length is discovered after lowering and committing the tail.
    let plan = computed_operand_reduction_plan(ReduceOp::Sum, 7, 1);
    let CollectionKernelPlan::TreeReduction(ref reduction) = plan else {
        panic!()
    };
    // Confirm this refusal is after the tail has allocated bindings and scratch,
    // rather than a pre-validation path that would pass without the boundary.
    let mut candidate = Lowering::new(&kernel, &target, &plan).unwrap();
    assert!(
        candidate
            .computed_operand_inner(reduction, MirCollectionOp::Sum)
            .is_err()
    );
    assert!(candidate.state.stages.tail.is_some());
    assert!(candidate.state.next_var > 0);
    let mut lowering = Lowering::new(&kernel, &target, &plan).unwrap();
    let before = format!(
        "{:?}:{:?}:{:?}",
        lowering.state, lowering.domain, lowering.explicit
    );
    let error = lowering
        .computed_operand(reduction, MirCollectionOp::Sum)
        .err()
        .unwrap();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. } if form == "a reduction whose operand disagrees with its plan")
    );
    assert_eq!(
        format!(
            "{:?}:{:?}:{:?}",
            lowering.state, lowering.domain, lowering.explicit
        ),
        before
    );

    // The enclosing fold can fail still later, after both stages succeeded.
    let plan = computed_operand_reduction_plan_with_workgroup(ReduceOp::Sum, 6, 1, 3);
    let CollectionKernelPlan::TreeReduction(ref reduction) = plan else {
        panic!()
    };
    let mut completed = Lowering::new(&kernel, &target, &plan).unwrap();
    assert!(
        completed
            .computed_operand(reduction, MirCollectionOp::Sum)
            .is_ok()
    );
    assert_eq!(completed.state.stages.prologue.len(), 1);
    assert!(completed.state.stages.tail.is_some());
    assert_eq!(completed.state.stages.scratch.len(), 2);
    let entry_error = lower_tensor_kernel(
        &kernel,
        &plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(entry_error, crate::LowerError::Unsupported { ref form, .. } if form == "a reduction workgroup that is not a power of two")
    );
    let mut lowering = Lowering::new(&kernel, &target, &plan).unwrap();
    let before = format!(
        "{:?}:{:?}:{:?}",
        lowering.state, lowering.domain, lowering.explicit
    );
    let error = lowering.reduction(reduction).err().unwrap();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. } if form == "a reduction workgroup that is not a power of two")
    );
    assert_eq!(
        format!(
            "{:?}:{:?}:{:?}",
            lowering.state, lowering.domain, lowering.explicit
        ),
        before
    );
}

#[test]
fn transpose_tail_refusal_restores_scalar_and_tiled_frames() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].terminator.kind = MirTerminatorKind::Unreachable;
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "rollback_transpose",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 2,
        n: 3,
        workgroup_x: 64,
        dispatch_x: 6,
        batched: None,
    });
    for target in [Target::cranelift(), Target::metal()] {
        let mut candidate = Lowering::new(&kernel, &target, &plan).unwrap();
        assert!(candidate.transpose_tail_inner(2, 3, None).is_err());
        assert!(candidate.state.next_var > 0);
        assert!(!candidate.state.slots.is_empty());
        if target.kind == radix_kir::TargetKind::Metal {
            assert!(!candidate.shared.is_empty());
        }
        let mut lowering = Lowering::new(&kernel, &target, &plan).unwrap();
        let before = format!(
            "{:?}:{:?}:{:?}",
            lowering.state, lowering.domain, lowering.explicit
        );
        let shared = lowering.shared.len();
        let error = lowering.transpose_tail(2, 3, None).unwrap_err();
        assert!(
            matches!(error, crate::LowerError::Unsupported { ref form, .. } if form == "a tensor expression that does not return")
        );
        assert_eq!(
            format!(
                "{:?}:{:?}:{:?}",
                lowering.state, lowering.domain, lowering.explicit
            ),
            before
        );
        assert_eq!(lowering.shared.len(), shared);
    }
}
