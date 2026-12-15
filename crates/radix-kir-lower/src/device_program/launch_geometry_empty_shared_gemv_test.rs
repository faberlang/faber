use super::*;
use radix_mir::shared_gemv::{SharedGemvProduct, SharedInputGemvPlan};

#[test]
fn empty_shared_gemv_checks_every_binding_before_skipping() {
    use MirKernelResourceAccess::{Read, Write};
    let plan = SharedInputGemvPlan {
        input: 0,
        width: 4,
        products: vec![
            SharedGemvProduct {
                weight: 1,
                output: 2,
                rows: 0,
            },
            SharedGemvProduct {
                weight: 3,
                output: 4,
                rows: 0,
            },
        ],
    };
    let mut kernel = unit(
        CollectionKernelPlan::SharedInputGemv(plan),
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, None),
            resource(3, Read, None),
            resource(4, Write, None),
        ],
    );
    kernel.resources[0].version.element_count = 4;
    let shapes = [vec![4], vec![0, 4], vec![0], vec![0, 4], vec![0]];
    assert!(kernel.plan.validate().is_ok());
    assert_eq!(
        launch_stages_for_call(&kernel, &shapes),
        Ok(LaunchStages::Empty)
    );
    let mut bad_shapes = shapes.clone();
    bad_shapes[3] = vec![0, 5];
    assert_eq!(
        launch_stages_for_call(&kernel, &bad_shapes)
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut wrong_count = kernel.clone();
    wrong_count.resources[1].version.element_count = 1;
    assert_eq!(
        launch_stages_for_call(&wrong_count, &shapes)
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut wrong_workgroup = kernel.clone();
    wrong_workgroup.launch.workgroup.x = 0;
    assert_eq!(
        launch_stages_for_call(&wrong_workgroup, &shapes)
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
}
