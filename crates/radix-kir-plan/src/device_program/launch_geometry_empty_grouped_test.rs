use super::*;
use crate::kernel_plan::GroupedMatMulPlan;
use radix_mir::abi::PackedStorageLayout;

#[test]
fn grouped_empty_launch_checks_shapes_and_structure() {
    use MirKernelResourceAccess::{Read, Write};
    for (m, k, n, groups) in [(0, 32, 4, 2), (3, 32, 0, 2), (3, 32, 4, 0), (3, 0, 4, 2)] {
        let plan = GroupedMatMulPlan {
            m,
            k,
            n,
            groups,
            layout: PackedStorageLayout::Q8_0,
            tile: MATMUL_TILE,
            workgroup_x: MATMUL_TILE,
            workgroup_y: MATMUL_TILE,
        };
        let shapes = [vec![m, k], vec![groups, k, n], vec![groups, m, n]];
        let resources = [Read, Read, Write]
            .into_iter()
            .enumerate()
            .map(|(i, access)| {
                let mut r = resource(i as u32, access, Some(shapes[i].clone()));
                r.version.element_count = shapes[i].iter().product();
                r
            })
            .collect();
        let mut kernel = unit(CollectionKernelPlan::GroupedMatMul(plan), resources);
        kernel.launch.workgroup.x = MATMUL_TILE;
        kernel.launch.workgroup.y = MATMUL_TILE;
        assert_eq!(
            launch_stages_for_call(&kernel, &shapes),
            Ok(LaunchStages::Empty)
        );
        let mut bad = shapes.clone();
        bad[2][0] += 1;
        assert!(launch_stages_for_call(&kernel, &bad).is_err());
        let mut invalid = kernel.clone();
        if let CollectionKernelPlan::GroupedMatMul(plan) = &mut invalid.plan {
            plan.tile = 0;
        }
        assert!(launch_stages_for_call(&invalid, &shapes).is_err());
        let mut invalid = kernel.clone();
        invalid.launch.workgroup.x = 0;
        assert!(launch_stages_for_call(&invalid, &shapes).is_err());
        let mut invalid = kernel.clone();
        if let CollectionKernelPlan::GroupedMatMul(plan) = &mut invalid.plan {
            plan.workgroup_y = 1;
        }
        assert!(launch_stages_for_call(&invalid, &shapes).is_err());
        let mut invalid = kernel.clone();
        invalid.resources[1].access = Write;
        assert!(launch_stages_for_call(&invalid, &shapes).is_err());
    }
}
