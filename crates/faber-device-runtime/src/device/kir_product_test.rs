use super::*;
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};

fn tiled_matmul_unit(entry: &str) -> radix_kir_lower::KernelUnit {
    use radix_kir_lower::kernel_plan::{
        MatMulDims, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy, SharedMemoryLayout,
    };
    let shared = SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 1,
        buffer_name: "wg".to_owned(),
    };
    radix_kir_lower::KernelUnit {
        function: radix_mir::MirFunctionId(0),
        entry: entry.to_owned(),
        library_operation: radix_kir_lower::device_plan_compiler::LibraryOperation::Generated,
        plan: radix_kir_lower::CollectionKernelPlan::TiledMatMul(MatMulPlan {
            dims: MatMulDims::Literal { m: 8, k: 4, n: 2 },
            m: 8,
            k: 4,
            n: 2,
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
        }),
        resources: Vec::new(),
        launch: radix_kir_lower::KernelLaunchPlan {
            workgroup: radix_mir::MirWorkgroupSize { x: 64, y: 1, z: 1 },
            dispatch_size: radix_mir::MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: radix_mir::MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

/// Every `TiledMatMul` unit this reader is handed is visited: a unit with no
/// emitted body is the hard error that says so, never a silent skip. The
/// classifier routes each unit to one family, so a family that dropped a
/// routed unit would leave it unnamed; a unit of another family's plan is not
/// this reader's to visit.
#[test]
fn a_tiled_matmul_unit_without_an_emission_is_visited_not_skipped() {
    let units = vec![
        tiled_matmul_unit("product"),
        radix_kir_lower::KernelUnit {
            plan: radix_kir_lower::CollectionKernelPlan::Elementwise,
            ..tiled_matmul_unit("lane")
        },
    ];
    let emissions = std::collections::BTreeMap::new();
    let types = radix::module::semantic::TypeTable::new();
    let mut sink = ModuleSink::dry();
    let error = kir_product_units(
        &units,
        &emissions,
        &types,
        &radix_mir::device::MirDeviceFunctionMetadataMap::default(),
        radix_kir::Determinism::Bounded,
        false,
        (
            DeviceClass::Cpu,
            DeviceCapabilities {
                compute_capability: ComputeCapability { major: 0, minor: 0 },
                sm_count: 0,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: 0,
                workgroup_shared_memory_min_bytes: 0,
                workgroup_shared_memory_max_bytes: 0,
                collective_width: 0,
                unified_memory: false,
            },
        ),
        None,
        &mut sink,
    )
    .err()
    .expect("the product unit has no emitted body");
    assert_eq!(
        error, "kernel `product` has no emitted body",
        "the reader names the unit it was routed"
    );
}
