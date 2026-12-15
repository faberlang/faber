use super::*;

#[test]
fn empty_rope_checks_row_table_and_plan_before_skipping() {
    use crate::kernel_plan::{PlanDim, RopePlan};
    use MirKernelResourceAccess::{Read, Write};
    let plan = CollectionKernelPlan::Rope(RopePlan {
        pos: PlanDim::Literal(0),
        dim: PlanDim::Literal(4),
        width: PlanDim::Literal(6),
        per_row: true,
        rows: PlanDim::Literal(0),
        rotate_half: false,
    });
    let kernel = unit(
        plan,
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, None),
        ],
    );
    let shapes = [vec![0, 6], vec![0, 2, 3], vec![0, 6]];
    assert!(kernel.plan.validate().is_ok());
    assert_eq!(
        launch_stages_for_call(&kernel, &shapes),
        Ok(LaunchStages::Empty)
    );
    for bad in [
        [vec![0, 6], vec![1, 2, 3], vec![0, 6]],
        [vec![0, 6], vec![0, 3, 3], vec![0, 6]],
        [vec![0, 6], vec![0, 2, 3], vec![0, 5]],
    ] {
        assert_eq!(
            launch_stages_for_call(&kernel, &bad).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
    }
    let mut wrong_type = kernel.clone();
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Float, NumericWidth::F32);
    wrong_type.resources[1].version.element_ty =
        MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    assert_eq!(
        launch_stages_for_call(&wrong_type, &shapes)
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
    let mut dynamic = kernel.clone();
    let CollectionKernelPlan::Rope(plan) = &mut dynamic.plan else {
        unreachable!()
    };
    plan.dim = PlanDim::Runtime;
    plan.rows = PlanDim::Runtime;
    let mut scalar = resource(3, Read, None);
    scalar.version.element_count = 1;
    dynamic.resources.insert(1, scalar);
    assert_eq!(
        launch_stages_for_call(&dynamic, &[vec![0, 6], vec![1], vec![0, 2, 3], vec![0, 6]]),
        Ok(LaunchStages::Empty)
    );
    dynamic.launch.workgroup.x = 0;
    assert_eq!(
        launch_stages_for_call(&dynamic, &[vec![0, 6], vec![1], vec![0, 2, 3], vec![0, 6]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
}
