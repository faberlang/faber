//! The classifier's contract: one recipe per unit, or one order-free refusal.

use super::{Recipe, recipe_of, recipe_of_plan};
use crate::kernel_plan::{
    AxisReductionPlan, GatherPlan, MatMulClass, MatMulDims, MatMulPlan, MatMulSharedMemory,
    OobPaddingPolicy, PlanDim, ReduceOp, ReductionPlan, RowOpDims, RowSoftmaxPlan,
    SharedMemoryLayout, SsmConv1dPlan, TransposePlan,
};
use crate::recipes::lower_plan;
use crate::{CollectionKernelPlan, DeviceResource, KernelLaunchPlan, KernelUnit, LowerError};
use radix_kir::{KernelTier, Target};
use radix_mir::{MirFunctionId, MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};

fn launch_plan() -> KernelLaunchPlan {
    KernelLaunchPlan {
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
    }
}

fn unit(entry: &str, plan: CollectionKernelPlan) -> KernelUnit {
    KernelUnit {
        function: MirFunctionId(0),
        entry: entry.to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan,
        resources: Vec::<DeviceResource>::new(),
        launch: launch_plan(),
    }
}

fn units() -> Vec<KernelUnit> {
    vec![
        unit(
            "gather",
            CollectionKernelPlan::Gather(GatherPlan {
                outer: 1,
                axis: 0,
                table_rows: PlanDim::Literal(8),
                table_cols: PlanDim::Literal(4),
                id_count: PlanDim::Literal(3),
            }),
        ),
        unit(
            "lane",
            CollectionKernelPlan::LaneGrid {
                source_resource: Some(0),
                rank: 1,
                nested_workgroup: None,
                group_outer_axes: None,
                head_axes: vec![],
            },
        ),
        unit("single", CollectionKernelPlan::SingleLane),
        unit("plain", CollectionKernelPlan::Elementwise),
        unit("unsupported", unsupported_plan()),
    ]
}

fn unsupported_plan() -> CollectionKernelPlan {
    CollectionKernelPlan::SsmConv1d(SsmConv1dPlan {
        length: 4,
        channels: 2,
        kernel_width: 2,
        layout: radix_mir::abi::PackedStorageLayout::F32,
    })
}

/// Every unit selects one recipe, or the one refusal by name: the gather to
/// the gather family, the lane-grid and single-lane launches to the lane
/// family, the elementwise expression to lane, and the unsupported plan refused by name.
#[test]
fn unit_selects_one_recipe_or_one_refusal() {
    let units = units();
    let answers: Vec<(String, Result<Recipe, LowerError>)> = units
        .iter()
        .map(|u| (u.entry.clone(), recipe_of(u).map_err(|e| e)))
        .collect();
    assert_eq!(answers[0], ("gather".to_owned(), Ok(Recipe::Gather)));
    assert_eq!(answers[1], ("lane".to_owned(), Ok(Recipe::Lane)));
    assert_eq!(answers[2], ("single".to_owned(), Ok(Recipe::Lane)));
    assert_eq!(answers[3], ("plain".to_owned(), Ok(Recipe::Lane)));
    assert_eq!(
        answers[4],
        (
            "unsupported".to_owned(),
            Err(LowerError::NotYet {
                recipe: "ssm conv1d"
            })
        )
    );
}

/// The classification reads the unit's plan alone: whatever order the units
/// are visited in, every unit gets the same answer.
#[test]
fn recipe_of_is_order_free() {
    let units = units();
    let forward: Vec<Result<Recipe, LowerError>> = units
        .iter()
        .map(recipe_of)
        .map(|r| r.map_err(|e| e))
        .collect();
    let mut reverse = units.clone();
    reverse.reverse();
    let backward: Vec<Result<Recipe, LowerError>> = reverse
        .iter()
        .rev()
        .map(recipe_of)
        .map(|r| r.map_err(|e| e))
        .collect();
    assert_eq!(forward, backward);
}

#[test]
fn direct_gemv_and_neighbouring_products_select_their_builders() {
    let shared = SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 1,
        buffer_name: "wg".to_owned(),
    };
    let mut mm = MatMulPlan {
        dims: MatMulDims::Literal { m: 8, k: 4, n: 1 },
        m: 8,
        k: 4,
        n: 1,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
        tile: 1,
        workgroup_x: 1,
        workgroup_y: 1,
        shared_memory: MatMulSharedMemory {
            shared_a: shared.clone(),
            shared_b: shared,
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    };
    assert_eq!(
        recipe_of_plan(&CollectionKernelPlan::TiledMatMul(mm.clone())),
        Ok(Recipe::Gemv)
    );
    mm.dims = MatMulDims::Literal { m: 4, k: 1, n: 16 };
    assert_eq!(
        recipe_of_plan(&CollectionKernelPlan::TiledMatMul(mm.clone())),
        Ok(Recipe::Product)
    );
    mm.dims = MatMulDims::Literal { m: 4, k: 1, n: 1 };
    assert_eq!(
        recipe_of_plan(&CollectionKernelPlan::TiledMatMul(mm.clone())),
        Ok(Recipe::Product)
    );
    mm.dims = MatMulDims::Literal { m: 8, k: 4, n: 1 };
    mm.right_transposed = true;
    assert_eq!(
        recipe_of_plan(&CollectionKernelPlan::TiledMatMul(mm.clone())),
        Ok(Recipe::Product)
    );
    mm.right_transposed = false;
    mm.dims = MatMulDims::Runtime {
        class: MatMulClass::Tiled,
    };
    assert_eq!(
        recipe_of_plan(&CollectionKernelPlan::TiledMatMul(mm)),
        Ok(Recipe::Product)
    );
}

/// The GEMV recipe names each product form it does not take, and the
/// classifier routes every one of them to the product recipe: a run-time
/// shaped product, a one-row product, a matrix product, and a literal
/// rank-one outer update (`k == 1`), which `crate::product` lowers.
#[test]
fn gemv_names_the_forms_it_refuses_and_routes_them_to_product() {
    let column = |name: &str| SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 1,
        buffer_name: name.to_owned(),
    };
    let mut mm = MatMulPlan {
        dims: MatMulDims::Literal { m: 9, k: 7, n: 1 },
        m: 9,
        k: 7,
        n: 1,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
        tile: 1,
        workgroup_x: 1,
        workgroup_y: 1,
        shared_memory: MatMulSharedMemory {
            shared_a: column("a"),
            shared_b: column("b"),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    };
    for (dims, form) in [
        (
            MatMulDims::Runtime {
                class: MatMulClass::Gemv,
            },
            "run-time shaped",
        ),
        (MatMulDims::Literal { m: 1, k: 7, n: 1 }, "one-row"),
        (MatMulDims::Literal { m: 9, k: 7, n: 3 }, "matrix product"),
        (
            MatMulDims::Literal { m: 9, k: 1, n: 1 },
            "rank-one outer update",
        ),
    ] {
        mm.dims = dims;
        assert!(
            matches!(
                crate::gemv_recipe::admit_plan(&mm),
                Err(LowerError::NotYet { recipe }) if recipe.contains(form)
            ),
            "{form}"
        );
        assert_eq!(
            recipe_of_plan(&CollectionKernelPlan::TiledMatMul(mm.clone())),
            Ok(Recipe::Product),
            "{form}"
        );
    }
}

#[test]
fn selected_recipe_can_require_session_lowering() {
    let plan = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
        dims: RowOpDims::Literal { rows: 2, width: 4 },
        axis: 1,
        batched: None,
    });
    assert_eq!(recipe_of_plan(&plan), Ok(Recipe::RowStats));
    assert_eq!(
        lower_plan(&plan, &Target::cranelift(), KernelTier::Default).err(),
        Some(LowerError::NotYet {
            recipe: "row softmax"
        })
    );
}

/// A refusal is identified by its recipe name, and `lower_plan` passes a
/// classifier refusal through unchanged.
#[test]
fn lower_plan_refusal_is_the_classifiers_refusal() {
    let plan = unsupported_plan();
    assert_eq!(
        recipe_of_plan(&plan).err(),
        Some(LowerError::NotYet {
            recipe: "ssm conv1d",
        })
    );
    assert_eq!(
        lower_plan(&plan, &Target::cranelift(), KernelTier::Default).err(),
        recipe_of_plan(&plan).err()
    );
}

#[test]
fn tensor_expression_plans_select_lane() {
    let plans = [
        CollectionKernelPlan::Transpose(TransposePlan {
            m: 2,
            n: 3,
            workgroup_x: 1,
            dispatch_x: 6,
            batched: None,
        }),
        CollectionKernelPlan::TreeReduction(ReductionPlan {
            op: ReduceOp::Sum,
            length: 1,
            workgroup_x: 1,
            partials: 1,
            shared_memory: SharedMemoryLayout {
                element_byte_width: 4,
                slot_count: 1,
                buffer_name: "wg".to_owned(),
            },
            barriers: Vec::new(),
            oob_padding: OobPaddingPolicy::ZeroFill,
        }),
        CollectionKernelPlan::AxisReduction(AxisReductionPlan {
            op: ReduceOp::Sum,
            axis: 0,
            projection: radix_mir::abi::ReducedProjection {
                axis_extent: 1,
                inner_stride: 1,
            },
        }),
    ];
    for plan in plans {
        assert_eq!(recipe_of_plan(&plan), Ok(Recipe::Lane));
    }
}
