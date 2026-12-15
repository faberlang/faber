use super::*;
use crate::kernel_plan::{SsmConv1dPlan, SsmScanPlan};
use radix_mir::abi::PackedStorageLayout;

#[test]
fn ssm_empty_sequence_checks_all_resources() {
    use MirKernelResourceAccess::{Read, Write};
    for (length, channels) in [(0, 3), (4, 0)] {
        let plan = SsmConv1dPlan {
            length,
            channels,
            kernel_width: 2,
            layout: PackedStorageLayout::F32,
        };
        let shapes = [vec![length, channels], vec![2, 3], vec![length, channels]];
        let mut kernel = unit(
            CollectionKernelPlan::SsmConv1d(plan),
            vec![
                resource(0, Read, None),
                resource(1, Read, Some(shapes[1].clone())),
                resource(2, Write, None),
            ],
        );
        kernel.resources[1].version.element_count = 6;
        assert_eq!(
            launch_stages_for_call(&kernel, &shapes),
            Ok(LaunchStages::Empty)
        );
        let mut bad = shapes.clone();
        bad[1] = vec![3, 2];
        assert!(launch_stages_for_call(&kernel, &bad).is_err());
        bad[1] = vec![2, 1, 3];
        assert!(launch_stages_for_call(&kernel, &bad).is_err());
        let mut missing_shape = kernel.clone();
        missing_shape.resources[1].version.shape = None;
        assert!(launch_stages_for_call(&missing_shape, &shapes).is_err());
        if let CollectionKernelPlan::SsmConv1d(plan) = &mut kernel.plan {
            plan.kernel_width = 0;
        }
        assert!(launch_stages_for_call(&kernel, &shapes).is_err());
    }
    for (length, state_dim) in [(0, 3), (4, 0)] {
        let plan = SsmScanPlan {
            length,
            state_dim,
            layout: PackedStorageLayout::F32,
        };
        let kernel = unit(
            CollectionKernelPlan::SsmScan(plan),
            vec![resource(0, Read, None), resource(1, Write, None)],
        );
        let shapes = [vec![length, state_dim], vec![length, state_dim]];
        assert_eq!(
            launch_stages_for_call(&kernel, &shapes),
            Ok(LaunchStages::Empty)
        );
        let mut bad = shapes.clone();
        bad[1][0] += 1;
        assert!(launch_stages_for_call(&kernel, &bad).is_err());
    }
}
