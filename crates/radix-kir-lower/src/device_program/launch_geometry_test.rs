//! Tests for call-shape launch geometry and structured refusals at the device-program boundary.

// Fixture casts are small known-in-range numbers.
#![allow(clippy::cast_possible_truncation)]
use super::*;
use crate::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use crate::kernel_plan::PlanEpsilon;
use crate::kernel_plan::{
    CausalMaskedSoftmaxPlan, CollectionKernelPlan, F32_ELEMENT_BYTE_WIDTH, LayerNormalizationPlan,
    MATMUL_SHARED_A_BUFFER_NAME, MATMUL_SHARED_B_BUFFER_NAME, MATMUL_TILE, MatMulPlan,
    MatMulSharedMemory, OobPaddingPolicy, ReduceOp, ReductionPlan, RmsNormalizationPlan, RowOpDims,
    SharedMemoryLayout, TRANSPOSE_WORKGROUP_X, TransposePlan,
};
use radix_mir::abi::{MirKernelResourceAccess, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{MirFunctionId, MirScalarLayout, MirType};
use radix_types::{NumericWidth, Primitive, TypeTable};

fn resource(
    index: u32,
    access: MirKernelResourceAccess,
    shape: Option<Vec<u64>>,
) -> DeviceResource {
    let mut types = TypeTable::new();
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(index),
            name: format!("b{index}"),
            role: if access == MirKernelResourceAccess::Read {
                BufferRole::Input
            } else {
                BufferRole::Output
            },
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty,
            element_count: 0,
            shape,
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: index,
        },
        access,
    }
}

fn unit(plan: CollectionKernelPlan, resources: Vec<DeviceResource>) -> KernelUnit {
    KernelUnit {
        function: MirFunctionId(0),
        entry: "k".to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan,
        resources,
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn elementwise() -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    unit(
        CollectionKernelPlan::Elementwise,
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, None),
        ],
    )
}

fn matmul() -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    let tile_slots = MATMUL_TILE * MATMUL_TILE;
    let slots = |name: &str| SharedMemoryLayout {
        element_byte_width: F32_ELEMENT_BYTE_WIDTH,
        slot_count: tile_slots,
        buffer_name: name.to_owned(),
    };
    let plan = CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: crate::kernel_plan::MatMulDims::Literal { m: 0, k: 0, n: 0 },
        m: 0,
        k: 0,
        n: 0,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: MATMUL_TILE,
        workgroup_x: MATMUL_TILE,
        workgroup_y: MATMUL_TILE,
        shared_memory: MatMulSharedMemory {
            shared_a: slots(MATMUL_SHARED_A_BUFFER_NAME),
            shared_b: slots(MATMUL_SHARED_B_BUFFER_NAME),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    });
    unit(
        plan,
        vec![
            resource(0, Read, Some(vec![0, 0])),
            resource(1, Read, Some(vec![0, 0])),
            resource(2, Write, Some(vec![0, 0])),
        ],
    )
}

fn error(code: &'static str, args: &[(&'static str, &str)]) -> GeometryError {
    GeometryError {
        code,
        args: args.iter().map(|(k, v)| (*k, (*v).to_owned())).collect(),
    }
}

fn flat(n: u64) -> Vec<Vec<u64>> {
    vec![vec![n]; 3]
}

#[test]
fn scatter_add_call_shape_checks_pairings_and_literal_plan() {
    use crate::kernel_plan::{PlanDim, ScatterAddPlan};
    let mut plan = ScatterAddPlan {
        id_count: PlanDim::Runtime,
        update_rows: PlanDim::Runtime,
        update_cols: PlanDim::Runtime,
        result_rows: PlanDim::Runtime,
        result_cols: PlanDim::Runtime,
        ids_layout: MirScalarLayout::U32,
        element_layout: MirScalarLayout::F32,
    };
    let mut kernel = unit(
        CollectionKernelPlan::ScatterAdd(plan),
        vec![
            resource(0, MirKernelResourceAccess::Read, None),
            resource(1, MirKernelResourceAccess::Read, None),
            resource(2, MirKernelResourceAccess::Write, None),
        ],
    );
    for resource in &mut kernel.resources {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    }
    assert!(check_scatter_add_shapes(&plan, &kernel, &[vec![3], vec![3, 2], vec![4, 2]]).is_ok());
    assert!(check_scatter_add_shapes(&plan, &kernel, &[vec![0], vec![0, 2], vec![4, 2]]).is_ok());
    assert!(check_scatter_add_shapes(&plan, &kernel, &[vec![3], vec![2, 2], vec![4, 2]]).is_err());
    assert!(check_scatter_add_shapes(&plan, &kernel, &[vec![3], vec![3, 1], vec![4, 2]]).is_err());
    assert!(check_scatter_add_shapes(&plan, &kernel, &[vec![3], vec![3, 2], vec![0, 2]]).is_ok());
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![3], vec![3, 2], vec![0, 2]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&kernel, &[vec![3], vec![2, 2], vec![0, 2]]).is_err());
    assert!(launch_stages_for_call(&kernel, &[vec![0], vec![0, 2], vec![4, 2]]).is_err());
    let mut wrong_count = kernel.clone();
    wrong_count.resources[1].version.element_count = 5;
    assert_eq!(
        launch_stages_for_call(&wrong_count, &[vec![3], vec![3, 2], vec![0, 2]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut zero_workgroup = kernel.clone();
    zero_workgroup.launch.workgroup.x = 0;
    assert_eq!(
        launch_stages_for_call(&zero_workgroup, &[vec![3], vec![3, 2], vec![0, 2]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let reordered = unit(
        CollectionKernelPlan::ScatterAdd(plan),
        vec![
            resource(0, MirKernelResourceAccess::Write, None),
            resource(1, MirKernelResourceAccess::Read, None),
            resource(2, MirKernelResourceAccess::Read, None),
        ],
    );
    assert!(
        check_scatter_add_shapes(&plan, &reordered, &[vec![4, 2], vec![3], vec![3, 2]]).is_ok()
    );
    assert!(
        check_scatter_add_shapes(&plan, &reordered, &[vec![4, 2], vec![3, 2], vec![3]]).is_ok()
    );
    plan.result_rows = PlanDim::Literal(5);
    assert!(check_scatter_add_shapes(&plan, &kernel, &[vec![3], vec![3, 2], vec![4, 2]]).is_err());
}

#[test]
fn generic_1d_geometry_table() {
    let wg = crate::device_program::GENERIC_1D_WORKGROUP_X;
    let max = GENERIC_1D_MAX_ELEMENTS;
    // (elements, grid x, block x)
    let table: [(u64, u32, u32); 6] = [
        (1, 1, 1),
        (2, 1, wg),
        (u64::from(wg), 1, wg),
        (u64::from(wg) + 1, 2, wg),
        (1000, 8, wg),
        // The bound itself still gets the wide workgroup.
        (max, max.div_ceil(u64::from(wg)) as u32, wg),
    ];
    for (elements, grid_x, block_x) in table {
        let got = geometry_for_call(&elementwise(), &flat(elements)).expect("covered");
        assert_eq!(
            got,
            CallGeometry {
                grid: [grid_x, 1, 1],
                block: [block_x, 1, 1]
            },
            "elements {elements}"
        );
    }
}

#[test]
fn runtime_elementwise_shapes_cover_equal_and_rank_extension_broadcast_operands() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut runtime = elementwise();
    for resource in &mut runtime.resources {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
        resource.version.shape = None;
    }

    let output = vec![2, 3];
    let valid = geometry_for_call(&runtime, &[output.clone(), vec![3], output.clone()])
        .expect("the runtime bias width is supplied by its call-site extent");
    assert_eq!(
        valid,
        CallGeometry {
            grid: [1, 1, 1],
            block: [crate::device_program::GENERIC_1D_WORKGROUP_X, 1, 1]
        }
    );

    let mismatch = geometry_for_call(&runtime, &[output.clone(), vec![4], output])
        .expect_err("a runtime bias width unlike the output trailing axis is not covered");
    assert_eq!(mismatch.code, GEOMETRY_SHAPE_NOT_COVERED);
}

#[test]
fn runtime_elementwise_scalar_result_has_no_tensor_shape_relation_to_check() {
    use MirKernelResourceAccess::{Read, Write};
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut runtime = unit(
        CollectionKernelPlan::Elementwise,
        vec![
            resource(0, Read, None),
            resource(1, Write, Some(Vec::new())),
        ],
    );
    runtime.resources[0].version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    let geometry = geometry_for_call(&runtime, &[vec![6], Vec::new()])
        .expect("a scalar result is not an elementwise tensor output");
    assert_eq!(
        geometry,
        CallGeometry {
            grid: [1, 1, 1],
            block: [1, 1, 1]
        }
    );
}

#[test]
fn runtime_elementwise_readwrite_buffer_is_an_output_domain() {
    use MirKernelResourceAccess::ReadWrite;
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut runtime = unit(
        CollectionKernelPlan::Elementwise,
        vec![resource(0, ReadWrite, None)],
    );
    runtime.resources[0].version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    assert_eq!(
        geometry_for_call(&runtime, &[vec![6]]),
        Ok(CallGeometry {
            grid: [1, 1, 1],
            block: [crate::device_program::GENERIC_1D_WORKGROUP_X, 1, 1]
        })
    );
}

#[test]
fn generic_1d_above_bound_keeps_signature_workgroup_until_index_limit() {
    // max + 1 loses the wide workgroup (existing rule): one thread per block.
    let got = geometry_for_call(&elementwise(), &flat(GENERIC_1D_MAX_ELEMENTS + 1)).expect("ok");
    assert_eq!(
        got,
        CallGeometry {
            grid: [(GENERIC_1D_MAX_ELEMENTS + 1) as u32, 1, 1],
            block: [1, 1, 1]
        }
    );
    // Past the 32-bit index the launch is refused.
    let beyond = i32::MAX as u64 + 1;
    assert_eq!(
        geometry_for_call(&elementwise(), &flat(beyond)),
        Err(error(
            GEOMETRY_SHAPE_NOT_COVERED,
            &[
                ("reason", "elements exceed 32-bit index"),
                ("elements", &beyond.to_string()),
                ("max", &GENERIC_1D_MAX_ELEMENTS.to_string()),
            ]
        ))
    );
}

#[test]
fn rowop_runtime_geometry() {
    use MirKernelResourceAccess::{Read, Write};
    let row_workgroup = MirWorkgroupSize {
        x: crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X,
        y: 1,
        z: 1,
    };
    let layer = CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
        dims: RowOpDims::Runtime {
            class: crate::kernel_plan::RowOpClass::RowReduction,
            shape: crate::kernel_plan::RowShape::all_runtime(2).unwrap(),
        },
        axis: 1,
        epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
    });
    let rms = |dims, width| {
        CollectionKernelPlan::RmsNormalization(crate::kernel_plan::RmsNormalizationPlan {
            dims,
            axis: 1,
            epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
            width,
        })
    };
    let mut layer_unit = unit(
        layer,
        vec![resource(0, Read, None), resource(1, Write, None)],
    );
    layer_unit.launch.workgroup = row_workgroup;
    let mut rms_unit = unit(
        rms(
            RowOpDims::Runtime {
                class: crate::kernel_plan::RowOpClass::RowReduction,
                shape: crate::kernel_plan::RowShape::all_runtime(2).unwrap(),
            },
            0,
        ),
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, None),
        ],
    );
    rms_unit.launch.workgroup = row_workgroup;

    // A single run-time plan handles different row counts and widths on successive calls.
    for (rows, width) in [(3_u64, 960_u64), (5, 2560)] {
        // Layer normalization takes the widened generic block.
        let layer_expected = Ok(CallGeometry {
            grid: [(rows * width).div_ceil(128) as u32, 1, 1],
            block: [128, 1, 1],
        });
        let row_expected = Ok(CallGeometry {
            grid: [rows as u32, 1, 1],
            block: [row_workgroup.x, 1, 1],
        });
        assert_eq!(
            geometry_for_call(&layer_unit, &[vec![rows, width], vec![rows, width]]),
            layer_expected
        );
        assert_eq!(
            geometry_for_call(
                &rms_unit,
                &[vec![rows, width], vec![width], vec![rows, width],],
            ),
            row_expected
        );
    }

    // Fixed-size RMS plans use the same cooperative one-workgroup-per-row geometry.
    let mut fixed_rms = unit(
        rms(
            RowOpDims::Literal {
                rows: 3,
                width: 960,
            },
            960,
        ),
        vec![
            resource(0, Read, Some(vec![3, 960])),
            resource(1, Read, Some(vec![960])),
            resource(2, Write, Some(vec![3, 960])),
        ],
    );
    fixed_rms.launch.workgroup = row_workgroup;
    assert_eq!(
        geometry_for_call(&fixed_rms, &[vec![3, 960], vec![960], vec![3, 960]],),
        Ok(CallGeometry {
            grid: [3, 1, 1],
            block: [row_workgroup.x, 1, 1],
        })
    );
}

#[test]
fn empty_row_softmax_checks_literal_and_runtime_shapes() {
    use crate::kernel_plan::{
        PlanDim, RowOpClass, RowShape, RowSoftmaxBatch, RowSoftmaxMask, RowSoftmaxPlan,
    };
    use MirKernelResourceAccess::{Read, Write};
    let make = |plan| {
        unit(
            CollectionKernelPlan::RowSoftmax(plan),
            vec![resource(0, Read, None), resource(1, Write, None)],
        )
    };
    let literal = make(RowSoftmaxPlan {
        dims: RowOpDims::Literal { rows: 0, width: 3 },
        axis: 2,
        batched: Some(RowSoftmaxBatch {
            batch: 0,
            width: 3,
            mask: None,
        }),
    });
    assert!(literal.plan.validate().is_ok());
    let mut masked = literal.clone();
    let CollectionKernelPlan::RowSoftmax(plan) = &mut masked.plan else {
        unreachable!()
    };
    plan.batched.as_mut().unwrap().mask = Some(RowSoftmaxMask {
        count: 3,
        scale: None,
    });
    masked.resources.insert(1, resource(2, Read, None));
    assert_eq!(
        launch_stages_for_call(&masked, &[vec![2, 0, 3], vec![1, 3], vec![2, 0, 3]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&masked, &[vec![2, 0, 3], vec![3, 1], vec![2, 0, 3]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    assert_eq!(
        launch_stages_for_call(&literal, &[vec![2, 0, 3], vec![2, 0, 3]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&literal, &[vec![2, 0, 3], vec![1, 0, 3]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let runtime = make(RowSoftmaxPlan {
        dims: RowOpDims::Runtime {
            class: RowOpClass::Generic1D,
            shape: RowShape::new(&[PlanDim::Runtime, PlanDim::Literal(3)]).unwrap(),
        },
        axis: 1,
        batched: None,
    });
    assert_eq!(
        launch_stages_for_call(&runtime, &[vec![0, 3], vec![0, 3]]),
        Ok(LaunchStages::Empty)
    );
    for shape in [vec![0, 0], vec![0, 4]] {
        assert_eq!(
            launch_stages_for_call(&runtime, &[shape.clone(), shape])
                .unwrap_err()
                .code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
    }
    let mut all_runtime = runtime.clone();
    let CollectionKernelPlan::RowSoftmax(plan) = &mut all_runtime.plan else {
        unreachable!()
    };
    plan.dims = RowOpDims::Runtime {
        class: RowOpClass::Generic1D,
        shape: RowShape::all_runtime(2).unwrap(),
    };
    assert_eq!(
        launch_stages_for_call(&all_runtime, &[vec![0, 0], vec![0, 0]])
            .unwrap_err()
            .code,
        GEOMETRY_EMPTY_REDUCTION_AXIS
    );
}

#[test]
fn empty_causal_softmax_checks_shape_and_reduction_axis() {
    use crate::kernel_plan::{PlanDim, RowOpClass, RowShape};
    use MirKernelResourceAccess::{Read, Write};
    let make = |dims, rows, cols| {
        unit(
            CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan { dims, rows, cols }),
            vec![resource(0, Read, None), resource(1, Write, None)],
        )
    };
    let literal = make(RowOpDims::Literal { rows: 0, width: 3 }, 0, 3);
    assert!(literal.plan.validate().is_ok());
    assert_eq!(
        launch_stages_for_call(&literal, &[vec![0, 3], vec![0, 3]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&literal, &[vec![0, 3], vec![0, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let runtime = make(
        RowOpDims::Runtime {
            class: RowOpClass::Generic1D,
            shape: RowShape::new(&[PlanDim::Runtime, PlanDim::Literal(3)]).unwrap(),
        },
        0,
        3,
    );
    assert_eq!(
        launch_stages_for_call(&runtime, &[vec![0, 3], vec![0, 3]]),
        Ok(LaunchStages::Empty)
    );
    for shapes in [
        [vec![0, 4], vec![0, 4]],
        [vec![0, 0], vec![0, 0]],
        [vec![0, 3], vec![1, 3]],
    ] {
        assert_eq!(
            launch_stages_for_call(&runtime, &shapes).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
    }
    let mut all_runtime = runtime.clone();
    let CollectionKernelPlan::CausalMaskedSoftmax(plan) = &mut all_runtime.plan else {
        unreachable!()
    };
    plan.dims = RowOpDims::Runtime {
        class: RowOpClass::Generic1D,
        shape: RowShape::all_runtime(2).unwrap(),
    };
    assert_eq!(
        launch_stages_for_call(&all_runtime, &[vec![0, 0], vec![0, 0]])
            .unwrap_err()
            .code,
        GEOMETRY_EMPTY_REDUCTION_AXIS
    );
    let mut bad = literal.clone();
    bad.launch.workgroup.x = 0;
    assert_eq!(
        launch_stages_for_call(&bad, &[vec![0, 3], vec![0, 3]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
}

#[test]
fn causal_softmax_geometry_tracks_runtime_and_row_reduction_bodies() {
    use crate::kernel_plan::RowOpClass;
    use MirKernelResourceAccess::{Read, Write};

    let runtime = unit(
        CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
            dims: RowOpDims::Runtime {
                class: RowOpClass::Generic1D,
                shape: crate::kernel_plan::RowShape::all_runtime(2).unwrap(),
            },
            rows: 0,
            cols: 0,
        }),
        vec![resource(0, Read, None), resource(1, Write, None)],
    );
    // The run-time body is the row softmax's guarded flat body, so its one-lane
    // placeholder workgroup widens to 128 lanes like the row softmax's: six
    // elements fit one workgroup.
    assert_eq!(
        geometry_for_call(&runtime, &[vec![2, 3], vec![2, 3]]),
        Ok(CallGeometry {
            grid: [1, 1, 1],
            block: [128, 1, 1],
        })
    );
    let mut stale_row_workgroup = runtime.clone();
    stale_row_workgroup.launch.workgroup = MirWorkgroupSize {
        x: crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X,
        y: 1,
        z: 1,
    };
    // A stale row-reduction workgroup does not select the literal plan's
    // row-per-workgroup launch: the run-time plan keeps its flat body.
    assert_eq!(
        geometry_for_call(&stale_row_workgroup, &[vec![2, 3], vec![2, 3]]),
        Ok(CallGeometry {
            grid: [1, 1, 1],
            block: [128, 1, 1],
        })
    );

    let lanes = crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X;
    let mut reduced = unit(
        CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
            dims: RowOpDims::Literal {
                rows: 36,
                width: 36,
            },
            rows: 36,
            cols: 36,
        }),
        vec![
            resource(0, Read, Some(vec![36, 36])),
            resource(1, Write, Some(vec![36, 36])),
        ],
    );
    reduced.launch.workgroup = MirWorkgroupSize {
        x: lanes,
        y: 1,
        z: 1,
    };
    let expected = CallGeometry {
        grid: [36, 1, 1],
        block: [lanes, 1, 1],
    };
    let shapes = [vec![36, 36], vec![36, 36]];
    assert_eq!(geometry_for_call(&reduced, &shapes), Ok(expected));
    assert_eq!(
        launch_stages_for_call(&reduced, &shapes),
        Ok(LaunchStages::Single(expected))
    );
    assert!(geometry_for_call(&reduced, &[vec![36, 36], vec![36, 35]]).is_err());
}

#[test]
fn layer_normalization_geometry_tracks_the_per_element_or_row_mapped_body() {
    // The aligned width admits the old cooperative geometry, but the Metal body has no
    // cooperative workgroup reduction. This small tensor stays on the per-element path; the
    // stale 32-lane signature must therefore dispatch every output rather than one group per row.
    let plan = CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
        dims: RowOpDims::Literal {
            rows: 3,
            width: 512,
        },
        axis: 1,
        epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
    });
    let resources = vec![
        resource(0, MirKernelResourceAccess::Read, Some(vec![3, 512])),
        resource(1, MirKernelResourceAccess::Write, Some(vec![3, 512])),
    ];
    let shapes = [vec![3, 512], vec![3, 512]];
    // The stale 32-lane signature cannot choose a workgroup-reduction geometry for this
    // per-element body. The flat launch covers one lane per output in the widened generic block.
    let expected = CallGeometry {
        grid: [12, 1, 1],
        block: [128, 1, 1],
    };

    let mut stale_row_signature = unit(plan.clone(), resources.clone());
    stale_row_signature.launch.workgroup = MirWorkgroupSize { x: 32, y: 1, z: 1 };
    assert_eq!(
        geometry_for_call(&stale_row_signature, &shapes),
        Ok(expected)
    );

    let generic = unit(plan, resources);
    assert_eq!(geometry_for_call(&generic, &shapes), Ok(expected));
}

#[test]
fn empty_dense_matmul_validates_shapes_before_skipping() {
    use crate::kernel_plan::{MatMulClass, matmul_barrier_schedule};
    let mut kernel = matmul();
    for resource in &mut kernel.resources {
        resource.version.shape = None;
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    }
    let CollectionKernelPlan::TiledMatMul(plan) = &mut kernel.plan else {
        unreachable!()
    };
    plan.dims = MatMulDims::Runtime {
        class: MatMulClass::Tiled,
    };
    plan.barriers = matmul_barrier_schedule();
    let shapes = [vec![0, 3], vec![3, 4], vec![0, 4]];
    assert_eq!(
        launch_stages_for_call(&kernel, &shapes),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![0, 3], vec![2, 4], vec![0, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![0, 3], vec![3, 4], vec![0, 5]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut wrong_count = kernel.clone();
    wrong_count.resources[1].version.element_count = 11;
    assert_eq!(
        launch_stages_for_call(&wrong_count, &shapes)
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let CollectionKernelPlan::TiledMatMul(plan) = &mut kernel.plan else {
        unreachable!()
    };
    plan.dims = MatMulDims::Literal { m: 0, k: 3, n: 4 };
    plan.m = 0;
    plan.k = 3;
    plan.n = 4;
    assert!(kernel.plan.validate().is_ok());
    assert_eq!(
        launch_stages_for_call(&kernel, &shapes),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![2, 0], vec![0, 4], vec![2, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let CollectionKernelPlan::TiledMatMul(plan) = &mut kernel.plan else {
        unreachable!()
    };
    plan.dims = MatMulDims::Runtime {
        class: MatMulClass::Tiled,
    };
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![2, 0], vec![0, 4], vec![2, 4]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![6, 2, 0], vec![6, 0, 4], vec![6, 2, 4]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![5, 2, 0], vec![2, 0, 4], vec![5, 2, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let CollectionKernelPlan::TiledMatMul(plan) = &mut kernel.plan else {
        unreachable!()
    };
    plan.dims = MatMulDims::Literal { m: 2, k: 0, n: 4 };
    plan.m = 2;
    plan.k = 0;
    plan.n = 4;
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![2, 0], vec![0, 4], vec![2, 4]]),
        Ok(LaunchStages::Empty)
    );
    let CollectionKernelPlan::TiledMatMul(plan) = &mut kernel.plan else {
        unreachable!()
    };
    plan.batch = 6;
    plan.right_batch = 6;
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![6, 2, 0], vec![0, 4], vec![6, 2, 4]]),
        Ok(LaunchStages::Empty)
    );
}

#[test]
fn tiled_matmul_geometry_is_the_verbatim_tile_grid() {
    // [10,16] x [16,20] -> [10,20]: grid (ceil(20/8), ceil(10/8)).
    let shapes = vec![vec![10, 16], vec![16, 20], vec![10, 20]];
    assert_eq!(
        geometry_for_call(&matmul(), &shapes),
        Ok(CallGeometry {
            grid: [3, 2, 1],
            block: [8, 8, 1]
        })
    );
    // A different runtime extent through the same unit gives a different grid.
    let shapes = vec![vec![64, 8], vec![8, 64], vec![64, 64]];
    assert_eq!(
        geometry_for_call(&matmul(), &shapes),
        Ok(CallGeometry {
            grid: [8, 8, 1],
            block: [8, 8, 1]
        })
    );
    // Inner dimensions that disagree are not covered.
    let shapes = vec![vec![8, 8], vec![9, 8], vec![8, 8]];
    assert_eq!(
        geometry_for_call(&matmul(), &shapes),
        Err(error(
            GEOMETRY_SHAPE_NOT_COVERED,
            &[("reason", "matmul inner dimensions differ")]
        ))
    );
}

#[test]
fn resident_transposed_right_operand_reads_its_physical_shape_reversed() {
    // The right resource is bound as the `[N, K]` source of a resident transposed view; the
    // operand law and the grid read it as the logical `[K, N]`.
    let mut unit = matmul();
    let CollectionKernelPlan::TiledMatMul(plan) = &mut unit.plan else {
        panic!("matmul fixture carries a tiled matmul plan");
    };
    plan.right_transposed = true;
    let shapes = vec![vec![10, 16], vec![20, 16], vec![10, 20]];
    assert_eq!(
        geometry_for_call(&unit, &shapes),
        Ok(CallGeometry {
            grid: [3, 2, 1],
            block: [8, 8, 1]
        })
    );
    let CollectionKernelPlan::TiledMatMul(plan) = &unit.plan else {
        unreachable!();
    };
    assert_eq!(
        matmul_operand_shapes(plan, &shapes).as_ref(),
        [vec![10, 16], vec![16, 20], vec![10, 20]].as_slice()
    );
    // The same physical shape without the flag disagrees on K.
    assert_eq!(
        geometry_for_call(&matmul(), &shapes),
        Err(error(
            GEOMETRY_SHAPE_NOT_COVERED,
            &[("reason", "matmul inner dimensions differ")]
        ))
    );
}

#[test]
fn transpose_geometry_uses_plan_lanes_over_input_elements() {
    use MirKernelResourceAccess::{Read, Write};
    let plan = CollectionKernelPlan::Transpose(TransposePlan {
        m: 0,
        n: 0,
        workgroup_x: TRANSPOSE_WORKGROUP_X,
        dispatch_x: 0,
        batched: None,
    });
    let unit = unit(
        plan,
        vec![resource(0, Read, None), resource(1, Write, None)],
    );
    assert_eq!(
        geometry_for_call(&unit, &[vec![5, 40], vec![40, 5]]),
        Ok(CallGeometry {
            grid: [4, 1, 1],
            block: [TRANSPOSE_WORKGROUP_X, 1, 1]
        })
    );
}

#[test]
fn runtime_transpose_geometry_rejects_output_shape_mismatch_before_launch() {
    use MirKernelResourceAccess::{Read, Write};
    let mut input = resource(0, Read, None);
    let mut output = resource(1, Write, None);
    input.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    output.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    let unit = unit(
        CollectionKernelPlan::Transpose(TransposePlan {
            m: 0,
            n: 0,
            workgroup_x: TRANSPOSE_WORKGROUP_X,
            dispatch_x: RUNTIME_SHAPED_ELEMENT_COUNT,
            batched: None,
        }),
        vec![input, output],
    );
    assert_eq!(
        geometry_for_call(&unit, &[vec![4, 5], vec![4, 5]]),
        Err(error(
            GEOMETRY_SHAPE_NOT_COVERED,
            &[("reason", "runtime transpose input and output shapes differ")]
        ))
    );
    assert!(geometry_for_call(&unit, &[vec![4, 5], vec![5, 4]]).is_ok());
    assert_eq!(
        launch_stages_for_call(&unit, &[vec![0, 5], vec![5, 0]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&unit, &[vec![0, 5], vec![0, 5]]).is_err());
}

#[test]
fn empty_literal_transpose_and_permute_validate_before_skipping() {
    use MirKernelResourceAccess::{Read, Write};
    let resources = || vec![resource(0, Read, None), resource(1, Write, None)];
    let transpose = unit(
        CollectionKernelPlan::Transpose(TransposePlan {
            m: 0,
            n: 3,
            workgroup_x: TRANSPOSE_WORKGROUP_X,
            dispatch_x: 0,
            batched: None,
        }),
        resources(),
    );
    assert!(transpose.plan.validate().is_ok());
    assert_eq!(
        launch_stages_for_call(&transpose, &[vec![0, 3], vec![3, 0]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&transpose, &[vec![0, 4], vec![4, 0]]).is_err());
    assert!(launch_stages_for_call(&transpose, &[vec![0, 3], vec![0, 3]]).is_err());

    let plan = crate::kernel_plan::PermutePlan {
        dims: vec![0, 3],
        map: vec![1, 0],
        elements: 0,
        workgroup: 64,
    };
    let mut permute = unit(CollectionKernelPlan::Permute(plan), resources());
    permute.launch.workgroup.x = 64;
    assert_eq!(
        launch_stages_for_call(&permute, &[vec![0, 3], vec![3, 0]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&permute, &[vec![0, 3], vec![0, 3]]).is_err());
}

#[test]
fn empty_logsumexp_outer_domain_is_noop_but_empty_axis_is_invalid() {
    use MirKernelResourceAccess::{Read, Write};
    let mut plan = crate::kernel_plan::LogSumExpPlan {
        dims: vec![0, 3],
        axis: 1,
        outer: 0,
        width: 3,
        inner: 1,
        vjp: false,
    };
    let make_unit = |plan| {
        unit(
            CollectionKernelPlan::LogSumExp(plan),
            vec![resource(0, Read, None), resource(1, Write, None)],
        )
    };
    let kernel = make_unit(plan.clone());
    assert!(kernel.plan.validate().is_ok());
    assert_eq!(
        launch_stages_for_call(&kernel, &[vec![0, 3], vec![0]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&kernel, &[vec![0, 3], vec![1]]).is_err());
    plan.dims = vec![2, 0];
    plan.outer = 2;
    plan.width = 0;
    let invalid = make_unit(plan);
    assert!(invalid.plan.validate().is_err());
    assert!(launch_stages_for_call(&invalid, &[vec![2, 0], vec![2]]).is_err());
}

#[test]
fn shape_count_mismatch_is_an_error() {
    assert_eq!(
        geometry_for_call(&elementwise(), &[vec![4], vec![4]]),
        Err(error(
            GEOMETRY_SHAPE_COUNT,
            &[("expected", "3"), ("actual", "2")]
        ))
    );
}

#[test]
fn rank_mismatch_is_an_error() {
    let shapes = vec![vec![4, 4], vec![4, 4], vec![4]];
    assert_eq!(
        geometry_for_call(&matmul(), &shapes),
        Err(error(
            GEOMETRY_RANK_MISMATCH,
            &[("resource", "2"), ("expected", "2"), ("actual", "1")]
        ))
    );
}

#[test]
fn empty_elementwise_grid_still_checks_shapes() {
    let empty = vec![vec![0], vec![0], vec![0]];
    let geometry = geometry_for_call(&elementwise(), &empty).expect("empty elementwise domain");
    assert_eq!(geometry.grid, [0, 1, 1]);
    assert_ne!(geometry.block[0], 0);
    let mismatch = vec![vec![4], vec![4], vec![0]];
    assert_eq!(
        geometry_for_call(&elementwise(), &mismatch)
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let scalar_output = vec![vec![0], vec![0], vec![]];
    assert_eq!(
        geometry_for_call(&elementwise(), &scalar_output)
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let overflow = vec![vec![u64::MAX, 2, 0], vec![0], vec![0]];
    assert_eq!(
        geometry_for_call(&elementwise(), &overflow)
            .unwrap_err()
            .code,
        GEOMETRY_EXTENT_OVERFLOW
    );
    assert_eq!(
        launch_stages_for_call(&elementwise(), &overflow)
            .unwrap_err()
            .code,
        GEOMETRY_EXTENT_OVERFLOW
    );
}

#[test]
fn extent_product_overflow_is_an_error() {
    let shapes = vec![vec![4], vec![4], vec![u64::MAX, 2]];
    assert_eq!(
        geometry_for_call(&elementwise(), &shapes),
        Err(error(GEOMETRY_EXTENT_OVERFLOW, &[("resource", "2")]))
    );
}

#[test]
fn elementwise_runtime_bias_width_mismatch_is_recoverable_before_dispatch() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut runtime = elementwise();
    for resource in &mut runtime.resources {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
        resource.version.shape = None;
    }
    let mismatch = geometry_for_call(&runtime, &[vec![3, 4], vec![5], vec![3, 4]])
        .expect_err("a runtime bias width that differs from the result is not silently reshaped");
    assert_eq!(mismatch.code, GEOMETRY_SHAPE_NOT_COVERED);
}

#[test]
fn rms_normalization_generic_body_has_flat_output_geometry() {
    use MirKernelResourceAccess::{Read, Write};

    let plan = CollectionKernelPlan::RmsNormalization(RmsNormalizationPlan {
        dims: RowOpDims::Literal { rows: 3, width: 4 },
        axis: 1,
        epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
        width: 4,
    });
    let unit = unit(
        plan,
        vec![
            resource(0, Read, Some(vec![3, 4])),
            resource(1, Read, Some(vec![4])),
            resource(2, Write, Some(vec![3, 4])),
        ],
    );
    assert_eq!(
        geometry_for_call(&unit, &[vec![3, 4], vec![4], vec![3, 4]]),
        Ok(CallGeometry {
            grid: [1, 1, 1],
            block: [128, 1, 1],
        })
    );
}

#[test]
fn uncovered_plan_is_a_named_error() {
    use MirKernelResourceAccess::{Read, Write};
    // Keep this fixture on a plan without a geometry arm so it guards the named fall-through.
    let plan = CollectionKernelPlan::Rope(crate::kernel_plan::RopePlan {
        pos: crate::kernel_plan::PlanDim::Literal(0),
        dim: crate::kernel_plan::PlanDim::Literal(4),
        width: crate::kernel_plan::PlanDim::Literal(4),
        per_row: true,
        rows: crate::kernel_plan::PlanDim::Literal(3),
        rotate_half: false,
    });
    let unit = unit(
        plan,
        vec![
            resource(0, Read, Some(vec![3, 4])),
            resource(1, Read, Some(vec![3, 2, 3])),
            resource(2, Write, Some(vec![3, 4])),
        ],
    );
    assert_eq!(
        geometry_for_call(&unit, &[vec![3, 4], vec![3, 2, 3], vec![3, 4]]),
        Err(error(GEOMETRY_PLAN_NOT_COVERED, &[("plan", "Rope")]))
    );
}

#[test]
fn layer_normalization_generic_geometry_uses_flat_output_count() {
    use MirKernelResourceAccess::{Read, Write};
    let plan =
        CollectionKernelPlan::LayerNormalization(crate::kernel_plan::LayerNormalizationPlan {
            dims: crate::kernel_plan::RowOpDims::Literal { rows: 1, width: 4 },
            axis: 0,
            epsilon: PlanEpsilon::Dynamic,
        });
    let unit = unit(
        plan,
        vec![resource(0, Read, None), resource(1, Write, None)],
    );
    assert_eq!(
        geometry_for_call(&unit, &[vec![4], vec![4]]),
        Ok(CallGeometry {
            grid: [1, 1, 1],
            block: [128, 1, 1],
        })
    );
}

#[test]
fn gather_geometry_uses_the_output_element_count() {
    use MirKernelResourceAccess::{Read, Write};
    // The plan carries no literal extents: the launch is derived from the
    // call-site output shape `[5, 4]` (20 elements), not from `T` or `D`.
    let plan = CollectionKernelPlan::Gather(crate::kernel_plan::GatherPlan {
        outer: 1,
        axis: 0,
        table_rows: crate::kernel_plan::PlanDim::Runtime,
        table_cols: crate::kernel_plan::PlanDim::Runtime,
        id_count: crate::kernel_plan::PlanDim::Runtime,
    });
    let unit = unit(
        plan,
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, None),
        ],
    );
    let got = geometry_for_call(&unit, &[vec![4, 4], vec![5], vec![5, 4]])
        .unwrap_or_else(|error| panic!("{error:?}"));
    assert_eq!(
        got,
        CallGeometry {
            grid: [20, 1, 1],
            block: [1, 1, 1],
        }
    );
    assert_eq!(
        launch_stages_for_call(&unit, &[vec![4, 4], vec![0], vec![0, 4]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&unit, &[vec![4, 0], vec![5], vec![5, 0]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&unit, &[vec![4, 4], vec![0], vec![0, 3]]).is_err());
    assert!(launch_stages_for_call(&unit, &[vec![4, 4], vec![0]]).is_err());
    let mut constrained = unit.clone();
    let CollectionKernelPlan::Gather(plan) = &mut constrained.plan else {
        unreachable!()
    };
    plan.table_cols = crate::kernel_plan::PlanDim::Literal(3);
    assert!(launch_stages_for_call(&constrained, &[vec![4, 4], vec![0], vec![0, 4]]).is_err());
    if let CollectionKernelPlan::Gather(plan) = &mut constrained.plan {
        plan.table_rows = crate::kernel_plan::PlanDim::Literal(4);
        plan.table_cols = crate::kernel_plan::PlanDim::Literal(4);
        plan.id_count = crate::kernel_plan::PlanDim::Literal(0);
    }
    assert_eq!(
        launch_stages_for_call(&constrained, &[vec![4, 4], vec![0], vec![0, 4]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&constrained, &[vec![4, 4], vec![0], vec![0, 3]]).is_err());
}

fn lane_grid(rank: u8) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    unit(
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        },
        vec![resource(0, Read, None), resource(1, Write, None)],
    )
}

fn nested_lane_grid(rank: u8, workgroup: u32) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    unit(
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank,
            nested_workgroup: Some(workgroup),
            group_outer_axes: None,
            head_axes: vec![],
        },
        vec![resource(0, Read, None), resource(1, Write, None)],
    )
}

#[test]
fn group_lane_grid_geometry_uses_named_source_coordinates() {
    let unit = unit(
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(1),
            rank: 1,
            nested_workgroup: None,
            group_outer_axes: Some(1),
            head_axes: vec![],
        },
        vec![
            resource(0, MirKernelResourceAccess::Read, None),
            resource(1, MirKernelResourceAccess::Read, None),
        ],
    );
    let geometry = geometry_for_call(&unit, &[vec![9], vec![4]]).unwrap();
    assert_eq!(geometry.grid, [4, 1, 1]);
    assert_eq!(
        geometry.block,
        [crate::kernel_plan::GRID_REDUCE_WORKGROUP, 1, 1]
    );
    assert!(geometry_for_call(&unit, &[vec![9], vec![2, 2]]).is_err());
}

#[test]
fn lane_grid_geometry_is_generic_1d_over_the_source_shape() {
    let wg = crate::device_program::GENERIC_1D_WORKGROUP_X;
    // (shape, grid x, block x): [7,5] is 35 lanes; [1,1] is one lane; one past
    // a workgroup multiple rounds the grid up.
    let single_row = u64::from(wg) + 1;
    let table: [(Vec<u64>, u32, u32); 3] = [
        (vec![7, 5], 1, wg),
        (vec![1, 1], 1, 1),
        (vec![single_row, 1], 2, wg),
    ];
    for (shape, grid_x, block_x) in table {
        let got = geometry_for_call(&lane_grid(2), &[shape.clone(), shape.clone()])
            .unwrap_or_else(|error| panic!("{shape:?}: {error:?}"));
        assert_eq!(
            got,
            CallGeometry {
                grid: [grid_x, 1, 1],
                block: [block_x, 1, 1]
            },
            "{shape:?}"
        );
    }
}

#[test]
fn rank1_singleton_lane_domain_dispatches_exactly_one_lane() {
    let got = geometry_for_call(&lane_grid(1), &[vec![1], vec![1]]).expect("one-lane shape");
    assert_eq!(
        got,
        CallGeometry {
            grid: [1, 1, 1],
            block: [1, 1, 1],
        }
    );
}

#[test]
fn lane_grid_geometry_names_its_failures() {
    let unit = lane_grid(2);
    let ok = vec![7, 5];
    assert_eq!(
        geometry_for_call(&unit, &[vec![7, 0], ok.clone()])
            .unwrap()
            .grid,
        [0, 1, 1]
    );
    assert_eq!(
        geometry_for_call(&unit, &[ok.clone(), vec![7, 0]]),
        Err(error(GEOMETRY_ZERO_EXTENT, &[("resource", "1")]))
    );
    assert_eq!(
        geometry_for_call(&nested_lane_grid(2, 32), &[vec![7, 0], ok.clone()])
            .unwrap()
            .grid,
        [0, 1, 1]
    );
    assert_eq!(
        geometry_for_call(&unit, &[vec![35], ok.clone()]),
        Err(error(
            GEOMETRY_RANK_MISMATCH,
            &[("resource", "0"), ("expected", "2"), ("actual", "1")]
        ))
    );
    assert_eq!(
        geometry_for_call(&unit, &[vec![u64::MAX, 2], ok.clone()]),
        Err(error(GEOMETRY_EXTENT_OVERFLOW, &[("resource", "0")]))
    );
    // Above the 32-bit index bound the generic rule refuses.
    let too_many = geometry_for_call(&unit, &[vec![1 << 20, 1 << 12], ok]).unwrap_err();
    assert_eq!(too_many.code, GEOMETRY_SHAPE_NOT_COVERED);
}

#[test]
fn lane_grid_is_not_admitted_to_the_generic_1d_list() {
    assert!(!crate::device_program::is_generic_1d_plan(
        &CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank: 2,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        }
    ));
    assert!(crate::device_program::is_generic_1d_plan(
        &CollectionKernelPlan::Elementwise
    ));
}

#[test]
fn nested_lane_grid_geometry_is_one_workgroup_per_outer_coordinate() {
    // (shape, width, grid x): the outer count is the product of the source
    // shape, the block is the width itself, and every coordinate owns one
    // whole workgroup — no rounded-up tail to guard.
    let table: [(Vec<u64>, u32, u32); 4] = [
        (vec![7, 5], 256, 35),
        (vec![1, 1], 256, 1),
        (vec![1024, 3], 64, 3072),
        (vec![1 << 20, 1], 256, 1 << 20),
    ];
    for (shape, width, grid_x) in table {
        let got = geometry_for_call(&nested_lane_grid(2, width), &[shape.clone(), shape.clone()])
            .unwrap_or_else(|error| panic!("{shape:?}: {error:?}"));
        assert_eq!(
            got,
            CallGeometry {
                grid: [grid_x, 1, 1],
                block: [width, 1, 1]
            },
            "{shape:?}"
        );
    }
}

#[test]
fn cooperative_outer_geometry_counts_only_outer_axes_and_checks_bounds() {
    let width = crate::kernel_plan::GRID_REDUCE_WORKGROUP;
    let reason = "thread group dispatch overflows";
    assert_eq!(
        cooperative_outer_geometry(3, &[2, 3, 11], 2, width, reason).unwrap(),
        CallGeometry {
            grid: [6, 1, 1],
            block: [width, 1, 1]
        },
    );
    assert_eq!(
        cooperative_outer_geometry(3, &[2, 3], 3, width, reason),
        Err(error(
            GEOMETRY_RANK_MISMATCH,
            &[("resource", "3"), ("expected", "3"), ("actual", "2")]
        )),
    );
    assert_eq!(
        cooperative_outer_geometry(3, &[2, 0], 2, width, reason).unwrap(),
        CallGeometry {
            grid: [0, 1, 1],
            block: [width, 1, 1]
        },
    );
    assert_eq!(
        cooperative_outer_geometry(3, &[u64::MAX, 2], 2, width, reason),
        Err(error(GEOMETRY_EXTENT_OVERFLOW, &[("resource", "3")])),
    );
}

#[test]
fn cooperative_group_geometry_checks_count_and_width() {
    let width = crate::kernel_plan::GRID_REDUCE_WORKGROUP;
    let reason = "thread group dispatch overflows";
    for outer in [1_u64, 15, u64::from(u32::MAX)] {
        assert_eq!(
            cooperative_grid_geometry(outer, width, reason).unwrap(),
            CallGeometry {
                grid: [u32::try_from(outer).unwrap(), 1, 1],
                block: [width, 1, 1]
            },
        );
    }
    assert_eq!(
        cooperative_grid_geometry(u64::MAX, width, reason),
        Err(error(GEOMETRY_EXTENT_OVERFLOW, &[("reason", reason)])),
    );
    assert_eq!(
        cooperative_grid_geometry(1, 0, reason),
        Err(error(
            GEOMETRY_SHAPE_NOT_COVERED,
            &[("reason", "zero workgroup")]
        )),
    );
    assert_eq!(
        cooperative_grid_geometry(u64::from(u32::MAX) + 1, width, reason)
            .unwrap_err()
            .code,
        GEOMETRY_EXTENT_OVERFLOW,
    );
}

#[test]
fn nested_lane_grid_geometry_uses_the_named_source_not_the_first_resource() {
    use MirKernelResourceAccess::{Read, Write};
    let unit = unit(
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(1),
            rank: 2,
            nested_workgroup: Some(256),
            group_outer_axes: None,
            head_axes: vec![],
        },
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, None),
        ],
    );
    let got = geometry_for_call(&unit, &[vec![2, 2], vec![3, 5], vec![3, 5]])
        .expect("named source shape is covered");
    assert_eq!(
        got,
        CallGeometry {
            grid: [15, 1, 1],
            block: [256, 1, 1]
        }
    );
}

#[test]
fn nested_lane_grid_geometry_names_its_failures() {
    let unit = nested_lane_grid(2, 256);
    let ok = vec![7, 5];
    // The shared shape and rank checks still run ahead of the nested route.
    assert_eq!(
        geometry_for_call(&unit, &[vec![35], ok.clone()]),
        Err(error(
            GEOMETRY_RANK_MISMATCH,
            &[("resource", "0"), ("expected", "2"), ("actual", "1")]
        ))
    );
    // A zero width cannot cover any dispatch; the launch is refused, not floored.
    assert_eq!(
        geometry_for_call(&nested_lane_grid(2, 0), &[ok.clone(), ok.clone()]),
        Err(error(
            GEOMETRY_SHAPE_NOT_COVERED,
            &[("reason", "zero workgroup")]
        ))
    );
    // The thread dispatch (outer count times width) must fit its carriers.
    assert_eq!(
        geometry_for_call(&unit, &[vec![u64::MAX, 1], ok.clone()]),
        Err(error(
            GEOMETRY_EXTENT_OVERFLOW,
            &[("reason", "nested reduce dispatch overflows")]
        ))
    );
    let wide = geometry_for_call(&nested_lane_grid(2, 2), &[vec![1 << 32, 1], ok]).unwrap_err();
    assert_eq!(wide.code, GEOMETRY_EXTENT_OVERFLOW);
}

fn grid_reduce_unit() -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    unit(
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 1,
            group_shape: None,
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(
                radix_mir::MirReduceOp::Max,
                4,
                1,
            ),
        },
        vec![resource(0, Read, None), resource(1, Write, None)],
    )
}

#[test]
fn virtual_grid_reduce_geometry_uses_bounding_extents_without_a_source_buffer() {
    let mut unit = grid_reduce_unit();
    unit.resources.remove(0);
    let CollectionKernelPlan::GridReduce {
        source_resource,
        virtual_extents,
        result_presence,
        rank,
        ..
    } = &mut unit.plan
    else {
        panic!("grid reduction");
    };
    *source_resource = None;
    *virtual_extents = Some(vec![3, 200]);
    *result_presence = Some("virtual_result_presence".into());
    *rank = 2;
    let LaunchStages::Staged([first, _]) =
        launch_stages_for_call(&unit, &[vec![1]]).expect("stages")
    else {
        panic!("staged reduction");
    };
    assert_eq!(first.grid, [3, 1, 1]);
}

fn stages(n: u64) -> [CallGeometry; 2] {
    let unit = grid_reduce_unit();
    match launch_stages_for_call(&unit, &[vec![n], vec![24]]).expect("stages") {
        LaunchStages::Staged(stages) => stages,
        LaunchStages::Single(_) | LaunchStages::Scan(_) | LaunchStages::Empty => {
            panic!("a GridReduce call is two stages")
        }
    }
}

#[test]
fn grid_reduce_stage_grids_at_the_boundary_sizes() {
    for (n, p) in [
        (1, 1),
        (255, 1),
        (256, 1),
        (257, 2),
        (262_144, 1024),
        (262_145, 1024),
        (1_388_964, 1024),
    ] {
        let [first, second] = stages(n);
        assert_eq!(
            first,
            CallGeometry {
                grid: [p, 1, 1],
                block: [256, 1, 1]
            },
            "phase 1 at n = {n}"
        );
        assert_eq!(
            second,
            CallGeometry {
                grid: [1, 1, 1],
                block: [256, 1, 1]
            },
            "phase 2 at n = {n}"
        );
    }
}

#[test]
fn grid_reduce_n_is_the_source_tensor_not_the_destination() {
    // A [600, 500] source reduced into a 24-element destination.
    let unit = grid_reduce_unit();
    let rank2 = match unit.plan.clone() {
        CollectionKernelPlan::GridReduce {
            workgroup,
            partials_cap,
            partial_layout,
            ..
        } => CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 2,
            group_shape: None,
            workgroup,
            partials_cap,
            partial_layout,
        },
        _ => unreachable!(),
    };
    let unit = KernelUnit {
        plan: rank2,
        ..unit
    };
    let got = launch_stages_for_call(&unit, &[vec![600, 500], vec![24]]).expect("stages");
    let LaunchStages::Staged([first, _]) = got else {
        panic!("staged");
    };
    assert_eq!(first.grid, [1024, 1, 1]);
}

/// An empty ungrouped reduced source is no launch at all (operator ruling
/// 2026-10-14): there is nothing to fold, so the dispatcher stores the
/// reduction's `coalesce` fallback and skips both stages. Any other zero
/// extent still has no launch geometry.
#[test]
fn grid_reduce_over_an_empty_source_is_no_launch() {
    let unit = grid_reduce_unit();
    assert_eq!(
        launch_stages_for_call(&unit, &[vec![0], vec![24]]),
        Ok(LaunchStages::Empty)
    );
    // The same call with one element is the usual two stages.
    assert!(matches!(
        launch_stages_for_call(&unit, &[vec![1], vec![24]]),
        Ok(LaunchStages::Staged(_))
    ));
    // A zero extent in the written resource is not an empty reduction.
    assert_eq!(
        launch_stages_for_call(&unit, &[vec![8], vec![0]]),
        Err(error(GEOMETRY_ZERO_EXTENT, &[("resource", "1")]))
    );
}

/// A grouped reduction has one bucket per output cell and the plan carries no
/// per-bucket fallback, so its empty source stays refused.
#[test]
fn a_grouped_grid_reduce_still_refuses_an_empty_source() {
    let unit = grid_reduce_unit();
    let CollectionKernelPlan::GridReduce {
        source_resource,
        rank,
        workgroup,
        partials_cap,
        partial_layout,
        ..
    } = unit.plan
    else {
        unreachable!()
    };
    let grouped = KernelUnit {
        plan: CollectionKernelPlan::GridReduce {
            source_resource,
            virtual_extents: None,
            result_presence: None,
            rank,
            group_shape: Some(vec![24]),
            workgroup,
            partials_cap,
            partial_layout,
        },
        ..unit
    };
    assert_eq!(
        launch_stages_for_call(&grouped, &[vec![0], vec![24]]),
        Err(error(GEOMETRY_ZERO_EXTENT, &[("resource", "0")]))
    );
}

#[test]
fn grid_reduce_refuses_rank_mismatch_and_the_single_entry() {
    let unit = grid_reduce_unit();
    assert_eq!(
        launch_stages_for_call(&unit, &[vec![4, 4], vec![24]])
            .unwrap_err()
            .code,
        GEOMETRY_RANK_MISMATCH
    );
    // The single-launch entry point does not pretend to cover two stages.
    assert_eq!(
        geometry_for_call(&unit, &[vec![256], vec![24]])
            .unwrap_err()
            .code,
        GEOMETRY_PLAN_NOT_COVERED
    );
}

#[test]
fn every_other_plan_is_one_stage_identical_to_geometry_for_call() {
    let unit = elementwise();
    let shapes = [vec![35], vec![35], vec![35]];
    assert_eq!(
        launch_stages_for_call(&unit, &shapes),
        geometry_for_call(&unit, &shapes).map(LaunchStages::Single)
    );
}

#[test]
fn grid_reduce_combine_entry_is_the_suffix_convention() {
    assert_eq!(
        grid_reduce_combine_entry("wave_speed"),
        "wave_speed_combine"
    );
}

#[test]
fn launched_entries_lists_every_stage_name_a_unit_launches() {
    use crate::kernel_plan::{GridReducePartialLayout, MatMulClass, MatMulDims};
    use MirKernelResourceAccess::{Read, Write};

    // A plain plan launches its one base entry.
    assert_eq!(launched_entries(&elementwise()), vec!["k".to_owned()]);

    // A whole-grid reduction adds its combination stage after the base entry.
    assert_eq!(
        launched_entries(&grid_reduce_unit()),
        vec!["k".to_owned(), "k_combine".to_owned()]
    );

    // A scan adds its summary and output-application stages after the base entry.
    let scan = unit(
        CollectionKernelPlan::Scan {
            source_resource: 0,
            rank: 1,
            workgroup: 256,
            blocks_cap: 1024,
            group_count: 16_384,
            partial_layout: GridReducePartialLayout {
                value_bytes: 4,
                coordinates: 0,
                seen: false,
            },
            element_bytes: 4,
            reverse: false,
        },
        vec![resource(0, Read, None), resource(1, Write, None)],
    );
    assert_eq!(
        launched_entries(&scan),
        vec!["k".to_owned(), "k_carries".to_owned(), "k_apply".to_owned()]
    );

    // A runtime-extent matmul launches one entry per class, `Tiled` first under the base name.
    let mut runtime = matmul();
    let mut plan = matmul_plan_of(&runtime);
    plan.dims = MatMulDims::Runtime {
        class: MatMulClass::Tiled,
    };
    runtime.plan = CollectionKernelPlan::TiledMatMul(plan);
    assert_eq!(
        launched_entries(&runtime),
        vec![
            "k".to_owned(),
            "k__one_row".to_owned(),
            "k__gemv".to_owned(),
            "k__simdgroup".to_owned()
        ]
    );

    // A literal matmul selects its class at build time and keeps the base entry.
    assert_eq!(launched_entries(&matmul()), vec!["k".to_owned()]);
}

/// The `MatMulPlan` inside a matmul fixture unit.
fn matmul_plan_of(unit: &KernelUnit) -> MatMulPlan {
    match &unit.plan {
        CollectionKernelPlan::TiledMatMul(plan) => plan.clone(),
        other => panic!("not a matmul unit: {other:?}"),
    }
}

#[test]
fn runtime_matmul_class_equals_the_literal_selection_per_shape() {
    use crate::kernel_plan::{MatMulClass, MatMulDims, simdgroup_matmul_admission};
    // (m, k, n, class): one per class, the section-5 rule-4 shapes, the
    // square/tall tile-multiple full-band shapes, and the n > 8192 and
    // n % 4 != 0 boundaries of the simdgroup predicate.
    let table = [
        (1, 960, 960, MatMulClass::OneRow),
        (16, 8, 1, MatMulClass::Gemv),
        (36, 64, 52, MatMulClass::Simdgroup),
        (2, 8, 4, MatMulClass::Simdgroup),
        (16, 64, 52, MatMulClass::Simdgroup),
        (64, 64, 64, MatMulClass::Simdgroup),
        (512, 64, 8, MatMulClass::Simdgroup),
        (37, 65, 31, MatMulClass::Tiled),
        (36, 64, 8192, MatMulClass::Simdgroup),
        (36, 64, 8196, MatMulClass::Tiled),
        (36, 64, 50, MatMulClass::Tiled),
        (16, 60, 52, MatMulClass::Tiled),
    ];
    let runtime = {
        let mut unit = matmul();
        let mut plan = matmul_plan_of(&unit);
        plan.dims = MatMulDims::Runtime {
            class: MatMulClass::Tiled,
        };
        unit.plan = CollectionKernelPlan::TiledMatMul(plan);
        unit
    };
    for (m, k, n, want) in table {
        // The literal path's own selection for the same numbers: a literal
        // plan through the emitter's predicates (m == 1, n == 1, the
        // simdgroup admission plus the row-major `n % 4` stage-read rule).
        let mut literal = matmul_plan_of(&matmul());
        literal.dims = MatMulDims::Literal { m, k, n };
        (literal.m, literal.k, literal.n) = (m, k, n);
        let literal_class = if literal.m == 1 {
            MatMulClass::OneRow
        } else if literal.n == 1 {
            MatMulClass::Gemv
        } else if simdgroup_matmul_admission(&literal).is_some() && literal.n.is_multiple_of(4) {
            MatMulClass::Simdgroup
        } else {
            MatMulClass::Tiled
        };
        assert_eq!(literal_class, want, "{m}x{k}x{n} literal");
        assert_eq!(
            crate::kernel_plan::matmul_class_for_extents(m, k, n),
            Some(literal_class),
            "{m}x{k}x{n} selection"
        );
        let shapes = vec![vec![m, k], vec![k, n], vec![m, n]];
        let launched = matmul_launch_plan(&matmul_plan_of(&runtime), &shapes).expect("launch plan");
        assert_eq!(
            launched.dims,
            MatMulDims::Runtime {
                class: literal_class
            },
            "{m}x{k}x{n} launch plan"
        );
        // The geometry is the literal tile grid for the same numbers.
        assert_eq!(
            geometry_for_call(&runtime, &shapes),
            geometry_for_call(&matmul(), &shapes),
            "{m}x{k}x{n} geometry"
        );
    }
}

#[test]
fn runtime_matmul_refuses_the_literal_only_outer_update() {
    use crate::kernel_plan::{MatMulClass, MatMulDims};
    let mut unit = matmul();
    let mut plan = matmul_plan_of(&unit);
    plan.dims = MatMulDims::Runtime {
        class: MatMulClass::Tiled,
    };
    unit.plan = CollectionKernelPlan::TiledMatMul(plan);
    let shapes = vec![vec![8, 1], vec![1, 8], vec![8, 8]];
    let error = geometry_for_call(&unit, &shapes).expect_err("K == 1 is literal-only");
    assert_eq!(error.code, GEOMETRY_SHAPE_NOT_COVERED);
    assert!(error.args[0].1.contains("K == 1 outer update"));
}

/// The [`matmul`] fixture with call-site-shape declarations that admit a
/// batched contraction: a rank-3 receiver, a rank-3 argument and a rank-3
/// output (`matmul()` declares `[2]` on every resource, which the shared rank
/// check would reject for the batched shapes). Its plan carries run-time
/// extents, the form the product dispatcher selects the class for.
fn batched_matmul() -> KernelUnit {
    let mut unit = matmul();
    for resource in &mut unit.resources {
        resource.version.shape = Some(vec![0, 0, 0]);
    }
    let mut plan = matmul_plan_of(&unit);
    plan.dims = crate::kernel_plan::MatMulDims::Runtime {
        class: crate::kernel_plan::MatMulClass::Tiled,
    };
    // A run-time plan carries no batch fact of its own: the call-site shapes
    // are the only source.
    plan.batch = 1;
    plan.right_batch = 1;
    unit.plan = CollectionKernelPlan::TiledMatMul(plan);
    unit
}

/// The batched launch is `dispatch_y = batch·ceil(M/tile)`: one padded
/// row-block per flattened batch index, `dispatch_x = ceil(N/tile)` unchanged.
#[test]
fn runtime_batched_matmul_geometry_is_the_padded_row_block_grid() {
    // [2,5,3] · [2,3,7]: ceil(7/8) = 1 on x, 2·ceil(5/8) = 2 on y.
    let shapes = vec![vec![2, 5, 3], vec![2, 3, 7], vec![2, 5, 7]];
    assert_eq!(
        geometry_for_call(&batched_matmul(), &shapes),
        Ok(CallGeometry {
            grid: [1, 2, 1],
            block: [8, 8, 1]
        })
    );
}

/// The right operand's batch axes must be an elementwise prefix of the
/// receiver's: `[3]` is not a prefix of `[2]`.
#[test]
fn runtime_batched_matmul_geometry_refuses_a_batch_prefix_mismatch() {
    let shapes = vec![vec![2, 5, 3], vec![3, 3, 7], vec![2, 5, 7]];
    let error = geometry_for_call(&batched_matmul(), &shapes).expect_err("prefix mismatch");
    assert_eq!(error.code, GEOMETRY_SHAPE_NOT_COVERED);
}

/// A batched call always launches the batched Tiled body, even where the same
/// extents would select `OneRow` unbatched (`m == 1`).
#[test]
fn runtime_batched_matmul_launch_plan_selects_the_tiled_class() {
    use crate::kernel_plan::{MatMulClass, MatMulDims};
    let shapes = vec![vec![2, 1, 3], vec![2, 3, 7], vec![2, 1, 7]];
    let launched = matmul_launch_plan(&matmul_plan_of(&batched_matmul()), &shapes)
        .expect("batched launch plan");
    assert_eq!(
        launched.dims,
        MatMulDims::Runtime {
            class: MatMulClass::Tiled
        }
    );
}

/// The K == 1 outer update stays literal-only, batched or not.
#[test]
fn runtime_batched_matmul_geometry_keeps_the_outer_update_refusal() {
    let shapes = vec![vec![2, 5, 1], vec![2, 1, 7], vec![2, 5, 7]];
    let error = geometry_for_call(&batched_matmul(), &shapes).expect_err("K == 1 outer update");
    assert_eq!(error.code, GEOMETRY_SHAPE_NOT_COVERED);
}

/// A matmul unit whose resources declare `declared_ranks` axes and whose
/// literal plan carries the batch facts `build.rs` derives for a
/// `[4,4]·[256,4,512]` contraction: the result batch (the longer prefix
/// product, here the right operand's 256) with `right_batch = 256`.
fn shorter_left_prefix_matmul(declared_ranks: [usize; 3]) -> KernelUnit {
    let mut unit = matmul();
    for (resource, rank) in unit.resources.iter_mut().zip(declared_ranks) {
        resource.version.shape = Some(vec![0; rank]);
    }
    let mut plan = matmul_plan_of(&unit);
    plan.dims = crate::kernel_plan::MatMulDims::Literal { m: 4, k: 4, n: 512 };
    (plan.m, plan.k, plan.n) = (4, 4, 512);
    // The left product is one; the plan's batch is the result batch.
    plan.batch = 256;
    plan.right_batch = 256;
    unit.plan = CollectionKernelPlan::TiledMatMul(plan);
    unit
}

/// A literal plan whose left operand carries the shorter batch prefix: the
/// grid folds the result batch (256), not the left product (1), and a right
/// prefix that does not extend the left's stays uncovered by name.
#[test]
fn tiled_matmul_geometry_admits_a_shorter_left_batch_prefix() {
    // [4,4] · [256,4,512] -> [256,4,512]: grid (ceil(512/8), 256·ceil(4/8)).
    let unit = shorter_left_prefix_matmul([2, 3, 3]);
    let shapes = vec![vec![4, 4], vec![256, 4, 512], vec![256, 4, 512]];
    assert_eq!(
        geometry_for_call(&unit, &shapes),
        Ok(CallGeometry {
            grid: [64, 256, 1],
            block: [8, 8, 1],
        })
    );
    // `[2]` is neither a prefix of `[3]` nor extended by it, so the shared
    // prefix law refuses the call even though the inner width agrees.
    let mismatch = shorter_left_prefix_matmul([3, 3, 3]);
    let shapes = vec![vec![2, 3, 4], vec![3, 4, 5], vec![2, 3, 5]];
    let error = geometry_for_call(&mismatch, &shapes).expect_err("prefix mismatch");
    assert_eq!(error.code, GEOMETRY_SHAPE_NOT_COVERED);
    assert_eq!(error.args[0].1, "matmul batch axes are not a prefix");
    // Rank above four stays refused.
    let rank_five = shorter_left_prefix_matmul([3, 5, 4]);
    let shapes = vec![vec![2, 4, 4], vec![2, 2, 4, 4, 512], vec![2, 2, 4, 512]];
    let error = geometry_for_call(&rank_five, &shapes).expect_err("rank five");
    assert_eq!(error.code, GEOMETRY_SHAPE_NOT_COVERED);
    assert_eq!(
        error.args[0].1,
        "matmul right operand is not rank 1 or 2 to 4"
    );
    // An unbatched call disagrees with the literal plan's batch facts.
    let unbatched = shorter_left_prefix_matmul([2, 2, 2]);
    let shapes = vec![vec![4, 4], vec![4, 512], vec![4, 512]];
    let error = geometry_for_call(&unbatched, &shapes).expect_err("batch disagreement");
    assert_eq!(error.code, GEOMETRY_SHAPE_NOT_COVERED);
    assert_eq!(
        error.args[0].1,
        "matmul batch disagrees with the literal plan"
    );
}

/// A run-time call whose left operand carries the shorter batch prefix
/// launches the batched Tiled body — the result batch, not the left product,
/// decides "batched" — and folds that batch into the grid's y axis.
#[test]
fn runtime_batched_matmul_launch_plan_selects_the_tiled_class_for_a_shorter_left_prefix() {
    use crate::kernel_plan::{MatMulClass, MatMulDims};
    let mut unit = shorter_left_prefix_matmul([2, 3, 3]);
    let mut plan = matmul_plan_of(&unit);
    plan.dims = MatMulDims::Runtime {
        class: MatMulClass::Tiled,
    };
    unit.plan = CollectionKernelPlan::TiledMatMul(plan);
    let shapes = vec![vec![4, 4], vec![256, 4, 512], vec![256, 4, 512]];
    let launched = matmul_launch_plan(&matmul_plan_of(&unit), &shapes).expect("launch plan");
    assert_eq!(
        launched.dims,
        MatMulDims::Runtime {
            class: MatMulClass::Tiled
        }
    );
    assert_eq!(
        geometry_for_call(&unit, &shapes),
        Ok(CallGeometry {
            grid: [64, 256, 1],
            block: [8, 8, 1],
        })
    );
}

fn grouped_grid_reduce_unit(group_shape: Vec<u64>) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    unit(
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 1,
            group_shape: Some(group_shape.clone()),
            workgroup: 4,
            partials_cap: 8,
            partial_layout: crate::kernel_plan::GridReducePartialLayout {
                value_bytes: 4,
                coordinates: 0,
                seen: false,
            },
        },
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, Some(group_shape)),
        ],
    )
}

#[test]
fn grouped_grid_reduce_stages_are_source_workgroups_times_buckets() {
    let unit = grouped_grid_reduce_unit(vec![4]);
    assert_eq!(unit.plan.group_count(), Some(4));
    assert_eq!(unit.plan.grid_reduce_partial_slots(), Some(32));

    // Nine source elements give P=3 with W=4; G=4 buckets gives P*G=12
    // stage-one workgroups and G=4 stage-two workgroups.
    let shapes = [vec![9], vec![9], vec![4]];
    let LaunchStages::Staged([stage1, stage2]) =
        launch_stages_for_call(&unit, &shapes).expect("grouped stages")
    else {
        panic!("GridReduce remains a two-stage plan");
    };
    assert_eq!(
        stage1,
        CallGeometry {
            grid: [12, 1, 1],
            block: [4, 1, 1],
        }
    );
    assert_eq!(
        stage2,
        CallGeometry {
            grid: [4, 1, 1],
            block: [4, 1, 1],
        }
    );
}

#[test]
fn grouped_grid_reduce_requires_the_output_shape_to_match_its_buckets() {
    let mut unit = grouped_grid_reduce_unit(vec![4]);
    unit.resources[2].version.shape = Some(vec![2, 2]);
    // Equal element counts do not make a rank-2 output the same bucket shape.
    let error = launch_stages_for_call(&unit, &[vec![9], vec![9], vec![2, 2]])
        .expect_err("output domain must match group shape");
    assert_eq!(error.code, GEOMETRY_SHAPE_NOT_COVERED);
}

/// The planned local-prefix launch must fit its flattened 32-bit lane domain.
#[test]
fn grouped_scan_lane_limit_refuses_only_an_unaddressable_first_stage() {
    use crate::kernel_plan::GridReducePartialLayout;
    use MirKernelResourceAccess::{Read, Write};

    let scan_unit = |group_count| {
        unit(
            CollectionKernelPlan::Scan {
                source_resource: 0,
                rank: 1,
                workgroup: 256,
                blocks_cap: 1024,
                group_count,
                partial_layout: GridReducePartialLayout {
                    value_bytes: 4,
                    coordinates: 0,
                    seen: false,
                },
                element_bytes: 4,
                reverse: false,
            },
            vec![resource(0, Read, None), resource(1, Write, None)],
        )
    };

    let fixture = scan_unit(16_384);
    let fixture_layout = scan_layout_for_call(&fixture, &[vec![262_144], vec![262_144]])
        .expect("the acceptance fixture reduces rows to fit the lane range");
    assert_eq!(fixture_layout.blocks, 1023);
    assert!(
        u32::try_from(
            fixture_layout.blocks * fixture_layout.groups * u64::from(fixture_layout.workgroup),
        )
        .is_ok()
    );

    // One 256-lane block over 2^24 buckets requires exactly 2^32 lanes.
    let too_many_buckets = scan_unit(1 << 24);
    let error = scan_layout_for_call(&too_many_buckets, &[vec![256], vec![256]])
        .expect_err("an unaddressable grouped first stage is refused");
    assert_eq!(error.code, GEOMETRY_SCAN_LANE_COUNT_LIMIT);
    assert_eq!(
        error.args,
        vec![
            ("elements", "256".to_owned()),
            ("buckets", "16777216".to_owned()),
            ("lanes", "4294967296".to_owned()),
            ("limit", "4294967295".to_owned()),
        ]
    );
}

#[test]
fn grouped_partial_rows_keep_stage_one_below_two_to_the_thirty_two_lanes() {
    use crate::kernel_plan::{
        GRID_REDUCE_PARTIALS_CAP, GRID_REDUCE_WORKGROUP, grouped_partial_rows,
    };
    let rows =
        |buckets| grouped_partial_rows(GRID_REDUCE_PARTIALS_CAP, GRID_REDUCE_WORKGROUP, buckets);
    // 1024 rows * 16383 buckets * 256 lanes still fits a 32-bit lane index;
    // 16384 buckets is exactly 2^32 lanes at 1024 rows, so one row goes.
    assert_eq!(rows(1), 1024);
    assert_eq!(rows(16_383), 1024);
    assert_eq!(rows(16_384), 1023);
    assert_eq!(rows(65_536), 255);
    assert_eq!(rows(1 << 30), 1, "never zero rows");
}

#[test]
fn grouped_grid_reduce_with_many_buckets_shrinks_its_source_rows() {
    use MirKernelResourceAccess::{Read, Write};
    let buckets = 16_384u64;
    let unit = unit(
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 1,
            group_shape: Some(vec![buckets]),
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout {
                value_bytes: 4,
                coordinates: 0,
                seen: false,
            },
        },
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, Some(vec![buckets])),
        ],
    );
    // 2^20 source elements would give 1024 rows; the launch keeps 1023.
    let shapes = [vec![1 << 20], vec![1 << 20], vec![buckets]];
    let LaunchStages::Staged([stage1, _]) =
        launch_stages_for_call(&unit, &shapes).expect("grouped stages")
    else {
        panic!("GridReduce remains a two-stage plan");
    };
    assert_eq!(stage1.grid, [1023 * 16_384, 1, 1]);
    assert!(u32::try_from(u64::from(stage1.grid[0]) * u64::from(stage1.block[0])).is_ok());
}

fn tree_reduction(partials: u64, workgroup_x: u32) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    let plan = CollectionKernelPlan::TreeReduction(ReductionPlan {
        op: ReduceOp::Sum,
        length: partials.saturating_mul(u64::from(workgroup_x)),
        workgroup_x,
        partials,
        shared_memory: SharedMemoryLayout {
            element_byte_width: F32_ELEMENT_BYTE_WIDTH,
            slot_count: workgroup_x,
            buffer_name: "partials".to_owned(),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
    });
    unit(
        plan,
        vec![resource(0, Read, None), resource(1, Write, None)],
    )
}

#[test]
fn tree_reduction_launches_one_workgroup_per_partial() {
    for (partials, workgroup_x) in [(1_u64, 256_u32), (2, 256), (3, 64), (1024, 128)] {
        let unit = tree_reduction(partials, workgroup_x);
        // The dispatch is `partials * workgroup_x` threads, so the shared
        // ceil rule yields exactly `partials` workgroups of `workgroup_x`.
        assert_eq!(
            geometry_for_call(
                &unit,
                &[vec![partials * u64::from(workgroup_x)], vec![partials]]
            ),
            Ok(CallGeometry {
                grid: [partials as u32, 1, 1],
                block: [workgroup_x, 1, 1],
            }),
            "partials {partials}, workgroup {workgroup_x}"
        );
    }
}

#[test]
fn tree_reduction_dispatch_overflow_is_an_extent_overflow() {
    let unit = tree_reduction(u64::MAX, 2);
    let result = geometry_for_call(&unit, &[vec![8], vec![1]]);
    assert_eq!(
        result.map_err(|error| error.code),
        Err(GEOMETRY_EXTENT_OVERFLOW)
    );
}

#[test]
fn tree_reduction_grid_past_u32_is_an_extent_overflow() {
    // The product fits u64, but the workgroup count does not fit a grid axis.
    let unit = tree_reduction(u64::from(u32::MAX) + 1, 1);
    let result = geometry_for_call(&unit, &[vec![8], vec![1]]);
    assert_eq!(
        result.map_err(|error| error.code),
        Err(GEOMETRY_EXTENT_OVERFLOW)
    );
}

#[test]
fn direct_gemv_effective_launch_keeps_64_lanes_and_retiles_rows() {
    for m in [2, 3, 4, 7, 320, 960, 1023] {
        let mut unit = matmul();
        let CollectionKernelPlan::TiledMatMul(plan) = &mut unit.plan else {
            unreachable!()
        };
        plan.m = m;
        plan.k = 37;
        plan.n = 1;
        plan.dims = MatMulDims::Literal { m, k: 37, n: 1 };
        unit.launch.workgroup = MirWorkgroupSize { x: 16, y: 4, z: 1 };
        let shapes = [vec![m, 37], vec![37, 1], vec![m, 1]];
        let geometry = geometry_for_call(&unit, &shapes).expect("four-row GEMV");
        assert_eq!(geometry.grid, [1, m.div_ceil(4) as u32, 1]);
        assert_eq!(geometry.block, [16, 4, 1]);
        let mut wrong = shapes;
        wrong[0][0] += 1;
        assert_eq!(
            geometry_for_call(&unit, &wrong).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
    }
}

#[test]
fn lane_head_geometry_counts_each_aligned_axis_once() {
    use crate::kernel_plan::LaneGridAxis::{Literal, Tensor};
    let axes = [
        Tensor {
            resource: 1,
            axis: 0,
            inclusive: false,
        },
        Literal(3),
    ];
    assert_eq!(
        super::lane_head_elements(&axes, &[vec![99], vec![2]]).unwrap(),
        6
    );
    assert_eq!(
        super::lane_head_elements(&axes, &[vec![99], vec![0]]).unwrap(),
        0
    );
    assert!(super::lane_head_elements(&axes, &[vec![99]]).is_err());
    assert!(super::lane_head_elements(&axes, &[vec![99], vec![u64::MAX]]).is_err());
    assert_eq!(
        super::lane_head_elements(&[Literal(u32::MAX), Literal(1)], &[]).unwrap(),
        u64::from(u32::MAX)
    );
    assert_eq!(
        super::lane_head_elements(&[Literal(u32::MAX), Literal(2)], &[])
            .unwrap_err()
            .code,
        GEOMETRY_EXTENT_OVERFLOW
    );
    assert_eq!(
        super::lane_head_elements(&[Literal(u32::MAX), Literal(0)], &[]).unwrap(),
        0
    );
}

#[test]
fn empty_lane_domain_checks_shapes_before_skipping_launch() {
    let unit = lane_grid(1);
    assert_eq!(
        launch_stages_for_call(&unit, &[vec![0], vec![0]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&unit, &[vec![0, 1], vec![0]]).is_err());
    assert!(launch_stages_for_call(&unit, &[vec![1], vec![0]]).is_err());
    assert!(matches!(
        launch_stages_for_call(&unit, &[vec![1], vec![1]]),
        Ok(LaunchStages::Single(_))
    ));
    let elementwise = elementwise();
    assert_eq!(
        launch_stages_for_call(&elementwise, &[vec![0], vec![0], vec![0]]),
        Ok(LaunchStages::Empty)
    );
    assert!(launch_stages_for_call(&elementwise, &[vec![0], vec![0]]).is_err());
    let nested = nested_lane_grid(2, 4);
    assert_eq!(
        launch_stages_for_call(&nested, &[vec![2, 0], vec![2, 0]]),
        Ok(LaunchStages::Empty)
    );
}

#[test]
fn tensor_argsort_runtime_axis_geometry_checks_shape_and_extent() {
    use crate::kernel_plan::{PlanDim, TopkPlan};
    use MirKernelResourceAccess::{Read, Write};
    use radix_mir::abi::recipe_shape::TopkSelection;
    let plan = TopkPlan {
        dims: vec![PlanDim::Runtime, PlanDim::Runtime, PlanDim::Runtime],
        axis: 1,
        selection: TopkSelection::FullAxis,
        descending: false,
        indices_only: true,
    };
    let unit = unit(
        CollectionKernelPlan::Topk(plan),
        vec![resource(0, Read, None), resource(1, Write, None)],
    );
    let shape = vec![2, 3, 4];
    assert!(matches!(
        launch_stages_for_call(&unit, &[shape.clone(), shape.clone()]),
        Ok(LaunchStages::Single(_))
    ));
    assert!(launch_stages_for_call(&unit, &[shape.clone(), vec![2, 2, 4]]).is_err());
    for shape in [vec![2, 0, 4], vec![0, 3, 4]] {
        assert_eq!(
            launch_stages_for_call(&unit, &[shape.clone(), shape]),
            Ok(LaunchStages::Empty)
        );
    }
    let boundary = vec![1, 1_u64 << 32, 1];
    let err = launch_stages_for_call(&unit, &[boundary.clone(), boundary]).unwrap_err();
    assert_eq!(err.code, GEOMETRY_EXTENT_OVERFLOW);
}

#[test]
fn empty_normalization_checks_shapes_and_reduction_axis() {
    use MirKernelResourceAccess::{Read, Write};
    let dims = RowOpDims::Runtime {
        class: crate::kernel_plan::RowOpClass::Generic1D,
        shape: crate::kernel_plan::RowShape::all_runtime(2).unwrap(),
    };
    let layer = unit(
        CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
            dims,
            axis: 1,
            epsilon: PlanEpsilon::Dynamic,
        }),
        vec![resource(0, Read, None), resource(1, Write, None)],
    );
    let rms = unit(
        CollectionKernelPlan::RmsNormalization(RmsNormalizationPlan {
            dims,
            axis: 1,
            epsilon: PlanEpsilon::Dynamic,
            width: 0,
        }),
        vec![
            resource(0, Read, None),
            resource(1, Read, None),
            resource(2, Write, None),
        ],
    );
    let mut layer = layer;
    let mut rms = rms;
    for resource in layer.resources.iter_mut().chain(&mut rms.resources) {
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    }
    for (unit, good, mismatch, zero_axis) in [
        (
            &layer,
            vec![vec![0, 4], vec![0, 4]],
            vec![vec![0, 4], vec![0, 3]],
            vec![vec![0, 0], vec![0, 0]],
        ),
        (
            &rms,
            vec![vec![0, 4], vec![4], vec![0, 4]],
            vec![vec![0, 4], vec![3], vec![0, 4]],
            vec![vec![0, 0], vec![0], vec![0, 0]],
        ),
    ] {
        assert_eq!(launch_stages_for_call(unit, &good), Ok(LaunchStages::Empty));
        assert_eq!(
            launch_stages_for_call(unit, &mismatch).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
        assert_eq!(
            launch_stages_for_call(unit, &zero_axis).unwrap_err().code,
            GEOMETRY_EMPTY_REDUCTION_AXIS
        );
    }
    let mut wrong_type = rms.clone();
    let mut types = TypeTable::new();
    wrong_type.resources[1].version.element_ty =
        MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    assert_eq!(
        launch_stages_for_call(&wrong_type, &[vec![0, 4], vec![4], vec![0, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut wrong_count = rms.clone();
    wrong_count.resources[1].version.element_count = 5;
    assert_eq!(
        launch_stages_for_call(&wrong_count, &[vec![0, 4], vec![4], vec![0, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut with_epsilon = rms.clone();
    let mut epsilon = resource(3, Read, None);
    epsilon.version.element_count = 1;
    with_epsilon.resources.insert(2, epsilon);
    assert_eq!(
        launch_stages_for_call(&with_epsilon, &[vec![0, 4], vec![4], vec![1], vec![0, 4]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&with_epsilon, &[vec![0, 4], vec![1], vec![1], vec![0, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut output_before_gamma = rms.clone();
    output_before_gamma.resources.swap(1, 2);
    assert_eq!(
        launch_stages_for_call(&output_before_gamma, &[vec![0, 4], vec![0, 4], vec![4]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&output_before_gamma, &[vec![0, 4], vec![0, 4], vec![3]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    let mut literal = layer.clone();
    if let CollectionKernelPlan::LayerNormalization(plan) = &mut literal.plan {
        plan.dims = RowOpDims::Literal { rows: 0, width: 4 };
    }
    assert_eq!(
        launch_stages_for_call(&literal, &[vec![0, 4], vec![0, 4]]),
        Ok(LaunchStages::Empty)
    );
    literal.launch.workgroup.x = 0;
    assert_eq!(
        launch_stages_for_call(&literal, &[vec![0, 4], vec![0, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
}

#[path = "launch_geometry_empty_rope_test.rs"]
mod empty_rope_tests;
#[path = "launch_geometry_empty_shared_gemv_test.rs"]
mod empty_shared_gemv_tests;

#[test]
fn empty_quantized_matmul_checks_shapes_and_structure() {
    use crate::kernel_plan::QuantizedMatMulPlan;
    use radix_mir::abi::PackedStorageLayout;
    let mut kernel = matmul();
    for resource in &mut kernel.resources {
        resource.version.shape = None;
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    }
    for (m, k, n) in [(0, 32, 4), (2, 32, 0), (2, 0, 4)] {
        kernel.plan = CollectionKernelPlan::QuantizedMatMul(QuantizedMatMulPlan {
            m,
            k,
            n,
            layout: PackedStorageLayout::Q8_0,
            tile: 8,
            workgroup_x: 8,
            workgroup_y: 8,
        });
        let spec = crate::quantized::QuantizedSpec {
            name: "empty_quantized".into(),
            layout: PackedStorageLayout::Q8_0,
            m,
            k,
            n,
            left: ("a".into(), radix_kir::ScalarType::F32),
            right: "b".into(),
            output: ("o".into(), radix_kir::ScalarType::F32),
            determinism: radix_kir::Determinism::Bounded,
        };
        let target = radix_kir::Target::metal();
        let program =
            crate::quantized::build(&spec, &target, radix_kir::KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let shapes = [vec![m, k], vec![k, n], vec![m, n]];
        assert_eq!(
            launch_stages_for_call(&kernel, &shapes),
            Ok(LaunchStages::Empty)
        );
        let bad = [vec![m, k], vec![k, n + 1], vec![m, n]];
        assert_eq!(
            launch_stages_for_call(&kernel, &bad).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
        let CollectionKernelPlan::QuantizedMatMul(plan) = &mut kernel.plan else {
            unreachable!()
        };
        plan.tile = 0;
        assert_eq!(
            launch_stages_for_call(&kernel, &shapes).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
    }
    let mut dense = matmul();
    for resource in &mut dense.resources {
        resource.version.shape = None;
        resource.version.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    }
    let CollectionKernelPlan::TiledMatMul(plan) = &mut dense.plan else {
        unreachable!()
    };
    plan.dims = MatMulDims::Runtime {
        class: crate::kernel_plan::MatMulClass::Tiled,
    };
    plan.barriers = crate::kernel_plan::matmul_barrier_schedule();
    assert_eq!(
        launch_stages_for_call(&dense, &[vec![2, 3, 2, 0], vec![2, 0, 4], vec![2, 3, 2, 4]]),
        Ok(LaunchStages::Empty)
    );
    assert_eq!(
        launch_stages_for_call(&dense, &[vec![6, 2, 0], vec![2, 0, 4], vec![6, 2, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    assert_eq!(
        launch_stages_for_call(&dense, &[vec![5, 2, 0], vec![2, 0, 4], vec![5, 2, 4]])
            .unwrap_err()
            .code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
}

#[path = "launch_geometry_empty_grouped_test.rs"]
mod empty_grouped_tests;

#[path = "launch_geometry_empty_ssm_test.rs"]
mod empty_ssm_tests;
