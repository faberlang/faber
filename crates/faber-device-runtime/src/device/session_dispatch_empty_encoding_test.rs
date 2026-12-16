use super::*;
use radix_kir_lower::kernel_plan::SsmScanPlan;
use radix_mir::abi::PackedStorageLayout;

#[test]
fn empty_ssm_rejects_a_result_with_a_different_encoding() {
    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "empty_scan", &mut types);
    kernel.resources.remove(1);
    for resource in &mut kernel.resources {
        resource.version.shape = Some(vec![0, 4]);
        resource.version.element_count = 0;
    }
    kernel.plan = CollectionKernelPlan::SsmScan(SsmScanPlan {
        length: 0,
        state_dim: 4,
        layout: PackedStorageLayout::F32,
    });
    let mut mismatched = kernel.clone();
    mismatched.resources[1].version.element_ty =
        MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    for (unit, should_fail) in [(kernel, false), (mismatched, true)] {
        let refusal = radix_kir_lower::recipes::recipe_of(&unit)
            .unwrap_err()
            .to_string();
        let dispatcher = SessionKernelDispatcher::new(
            session(),
            b"kernel void empty_scan() {}".to_vec(),
            vec![unit],
            &types,
        )
        .expect("dispatcher");
        let mut kir = crate::device::KirRowUnits::default();
        kir.not_yet
            .push(("empty_scan".to_owned(), refusal, DeviceRefusalClass::NotYet));
        dispatcher.borrow_mut().set_kir_units(kir);
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [zero_tensor(&[0, 4]), zero_tensor(&[0, 4])];
        let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
        if should_fail {
            assert_eq!(result.unwrap_err().issue, E_INVALID_ARGS);
        } else {
            result.expect("matching encodings");
        }
        assert!(dispatcher.borrow().launch_log().is_empty());
    }
}

#[test]
fn empty_ssm_convolution_checks_kernel_layout() {
    use radix_kir_lower::kernel_plan::SsmConv1dPlan;
    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "empty_conv", &mut types);
    for (resource, shape) in kernel
        .resources
        .iter_mut()
        .zip([vec![0, 4], vec![2, 4], vec![0, 4]])
    {
        resource.version.element_count = shape.iter().product();
        resource.version.shape = Some(shape);
    }
    kernel.plan = CollectionKernelPlan::SsmConv1d(SsmConv1dPlan {
        length: 0,
        channels: 4,
        kernel_width: 2,
        layout: PackedStorageLayout::F32,
    });
    let mut mismatched = kernel.clone();
    if let CollectionKernelPlan::SsmConv1d(plan) = &mut mismatched.plan {
        plan.layout = PackedStorageLayout::F16;
    }
    for (unit, should_fail) in [(kernel, false), (mismatched, true)] {
        let refusal = radix_kir_lower::recipes::recipe_of(&unit)
            .unwrap_err()
            .to_string();
        let dispatcher = SessionKernelDispatcher::new(
            session(),
            b"kernel void empty_conv() {}".to_vec(),
            vec![unit],
            &types,
        )
        .expect("dispatcher");
        let mut kir = crate::device::KirRowUnits::default();
        kir.not_yet
            .push(("empty_conv".to_owned(), refusal, DeviceRefusalClass::NotYet));
        dispatcher.borrow_mut().set_kir_units(kir);
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [
            zero_tensor(&[0, 4]),
            zero_tensor(&[2, 4]),
            zero_tensor(&[0, 4]),
        ];
        let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
        if should_fail {
            assert_eq!(result.unwrap_err().issue, E_INVALID_ARGS);
        } else {
            result.expect("matching kernel layout");
        }
        assert!(dispatcher.borrow().launch_log().is_empty());
    }
}

#[test]
fn empty_attention_projection_checks_weight_layout() {
    use radix_kir_lower::kernel_plan::{BatchedAttentionKind, BatchedAttentionPlan};
    let mut types = TypeTable::new();
    let mut kernel = unit(KA, "empty_projection", &mut types);
    for (resource, shape) in
        kernel
            .resources
            .iter_mut()
            .zip([vec![0, 24], vec![24, 24], vec![2, 3, 0, 4]])
    {
        resource.version.element_count = shape.iter().product();
        resource.version.shape = Some(shape);
    }
    kernel.plan = CollectionKernelPlan::BatchedAttention(BatchedAttentionPlan {
        kind: BatchedAttentionKind::ProjectionQ,
        kv_heads: 2,
        q_per_kv: 3,
        seq: 0,
        head_dim: 4,
        hidden: 24,
        layout: Some(PackedStorageLayout::F32),
        rotate_half: false,
        output_strides: [4, 4, 4, 1],
        scale_bits: 0,
        decode_outputs_per_workgroup: None,
    });
    let mut mismatched = kernel.clone();
    if let CollectionKernelPlan::BatchedAttention(plan) = &mut mismatched.plan {
        plan.layout = Some(PackedStorageLayout::F16);
    }
    for (unit, should_fail) in [(kernel, false), (mismatched, true)] {
        let dispatcher = SessionKernelDispatcher::new(
            session(),
            b"kernel void empty_projection() {}".to_vec(),
            vec![unit],
            &types,
        )
        .expect("dispatcher");
        let mut kir = crate::device::KirRowUnits::default();
        kir.not_yet.push((
            "empty_projection".to_owned(),
            "batched attention projection".to_owned(),
            DeviceRefusalClass::NotYet,
        ));
        dispatcher.borrow_mut().set_kir_units(kir);
        let hook: ResidencyHook = dispatcher.clone();
        let mut args = [
            zero_tensor(&[0, 24]),
            zero_tensor(&[24, 24]),
            zero_tensor(&[2, 3, 0, 4]),
        ];
        let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
        if should_fail {
            assert_eq!(result.unwrap_err().issue, E_INVALID_ARGS);
        } else {
            result.expect("matching weight layout");
        }
        assert!(dispatcher.borrow().launch_log().is_empty());
    }
}

#[test]
fn empty_attention_scores_and_softmax_reject_mismatched_output_encoding() {
    use radix_kir_lower::kernel_plan::{BatchedAttentionKind, BatchedAttentionPlan};
    for scores in [true, false] {
        let mut types = TypeTable::new();
        let mut kernel = unit(KA, "empty_attention", &mut types);
        if !scores {
            kernel.resources.remove(1);
        }
        let shapes = if scores {
            vec![vec![2, 3, 0, 4], vec![2, 0, 4], vec![2, 3, 0, 0]]
        } else {
            vec![vec![2, 3, 0, 0], vec![2, 3, 0, 0]]
        };
        for (resource, shape) in kernel.resources.iter_mut().zip(&shapes) {
            resource.version.element_count = shape.iter().product();
            resource.version.shape = Some(shape.clone());
        }
        kernel.plan = CollectionKernelPlan::BatchedAttention(BatchedAttentionPlan {
            kind: if scores {
                BatchedAttentionKind::Scores
            } else {
                BatchedAttentionKind::Softmax
            },
            kv_heads: 2,
            q_per_kv: 3,
            seq: 0,
            head_dim: 4,
            hidden: 24,
            layout: None,
            rotate_half: false,
            output_strides: [4, 4, 4, 1],
            scale_bits: 1.0f32.to_bits(),
            decode_outputs_per_workgroup: None,
        });
        let mut mismatched = kernel.clone();
        mismatched.resources.last_mut().unwrap().version.element_ty =
            MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
        for (unit, should_fail) in [(kernel, false), (mismatched, true)] {
            let dispatcher = SessionKernelDispatcher::new(
                session(),
                b"kernel void empty_attention() {}".to_vec(),
                vec![unit],
                &types,
            )
            .expect("dispatcher");
            let mut kir = crate::device::KirRowUnits::default();
            kir.not_yet.push((
                "empty_attention".to_owned(),
                "batched attention".to_owned(),
                DeviceRefusalClass::NotYet,
            ));
            dispatcher.borrow_mut().set_kir_units(kir);
            let hook: ResidencyHook = dispatcher.clone();
            let mut args: Vec<_> = shapes
                .iter()
                .map(|shape| zero_tensor(&shape.iter().map(|&d| d as usize).collect::<Vec<_>>()))
                .collect();
            let result = hook.borrow_mut().dispatch(KA, &mut args, Span::default());
            if should_fail {
                assert_eq!(result.unwrap_err().issue, E_INVALID_ARGS, "scores={scores}");
            } else {
                result.expect("matching encodings");
            }
            assert!(dispatcher.borrow().launch_log().is_empty());
        }
    }
}
