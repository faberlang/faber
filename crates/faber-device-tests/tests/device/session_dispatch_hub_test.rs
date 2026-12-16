//! Hardware and CLIF-JIT integration tests for device session dispatch.
//!
//! Production dispatch code lives in `faber-device-runtime`; these tests drive
//! `crate::package::clif_device::test_support`.

#[allow(unused_imports)]
pub(crate) use faber_device_runtime::device::session_dispatch::*;
#[allow(unused_imports)]
use faber_device_runtime::device::*;
#[allow(unused_imports)]
use faber_device_runtime::radix_device_core;
#[allow(unused_imports)]
use faber_device_runtime::radix_device_core::error::{
    E_DEVICE_UNSUPPORTED, E_DEVICE_UNSUPPORTED_NOT_YET, E_INVALID_ARGS,
};
#[allow(unused_imports)]
use faber_device_runtime::radix_device_core::session::DeviceSession;
#[allow(unused_imports)]
use radix::module::lexer::Span;
#[allow(unused_imports)]
use radix_kir_lower::device_program::KernelUnit;
#[allow(unused_imports)]
use radix_kir_lower::device_program::launch_geometry::launch_stages_for_call;
#[allow(unused_imports)]
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
#[allow(unused_imports)]
use radix_mir::MirFunctionId;
#[allow(unused_imports)]
use radix_mir::abi::MirKernelResourceAccess;
#[allow(unused_imports)]
use radix_mir_values::dense::{DenseKind, DenseStorage};
#[allow(unused_imports)]
use radix_mir_values::kernel_dispatch::{
    DeviceToken, ElementRange, KernelDispatcher, ResidencyHook,
};
#[allow(unused_imports)]
use radix_mir_values::value::TensorValue;
#[allow(unused_imports)]
use radix_mir_values::{RunnerError, Value};
#[allow(unused_imports)]
use radix_types::{NumericWidth, Primitive, TypeTable};
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::rc::Rc;
#[allow(unused_imports)]
use std::sync::Arc;

#[allow(dead_code)]
mod session_dispatch_fixture_test {
    use super::*;
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::device_program::{
        Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
        DeviceResource, KernelLaunchPlan,
    };
    use radix_mir::MirType;
    use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
    use radix_mir::layout::MirTensorStorageLayout;

    pub(super) fn unit(function: MirFunctionId, entry: &str, types: &mut TypeTable) -> KernelUnit {
        use MirKernelResourceAccess::{Read, Write};
        let element_ty =
            MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
        let resource = |index: u32, access: MirKernelResourceAccess| DeviceResource {
            buffer: BufferIdentity {
                id: BufferId(index),
                name: format!("b{index}"),
                role: if access == Read {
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
                element_count: 4,
                shape: Some(vec![4]),
                reduced_projection: None,
            },
            binding: Binding {
                group: 0,
                binding: index,
            },
            access,
        };
        KernelUnit {
            function,
            entry: entry.to_owned(),
            library_operation: LibraryOperation::Generated,
            plan: CollectionKernelPlan::Elementwise,
            resources: vec![resource(0, Read), resource(1, Read), resource(2, Write)],
            launch: KernelLaunchPlan {
                workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
                dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
                workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
            },
        }
    }

    pub(super) fn gradient_unit(
        function: MirFunctionId,
        entry: &str,
        types: &mut TypeTable,
    ) -> KernelUnit {
        let mut unit = unit(function, entry, types);
        let read = unit.resources[0].clone();
        let mut tensor = unit.resources[2].clone();
        tensor.buffer.id = BufferId(1);
        tensor.buffer.name = "b1".to_owned();
        tensor.binding.binding = 1;
        tensor.version.shape = Some(vec![4]);
        let mut scalar = unit.resources[2].clone();
        scalar.buffer.id = BufferId(2);
        scalar.buffer.name = "b2".to_owned();
        scalar.binding.binding = 2;
        scalar.version.shape = Some(Vec::new());
        unit.resources = vec![read, tensor, scalar];
        unit
    }

    pub(super) fn receipt_unit(
        function: MirFunctionId,
        entry: &str,
        types: &mut TypeTable,
    ) -> KernelUnit {
        let mut unit = gradient_unit(function, entry, types);
        let scalar = unit.resources[2].clone();
        unit.resources = vec![unit.resources[0].clone(), scalar];
        unit
    }
}

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "air_lane_vjp_hw_test.rs"]
mod air_lane_vjp_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "companion_transpose_vjp_hw_test.rs"]
mod companion_transpose_vjp_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "composed_backward_hw_test.rs"]
mod composed_backward_hw_test;

#[cfg(all(
    test,
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif",
    feature = "test-device"
))]
#[path = "cross_package_ad_hw_test.rs"]
mod cross_package_ad_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "a1_ladder_hw_test.rs"]
mod a1_ladder_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "a1_rowops_hw_test.rs"]
mod a1_rowops_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "a2_ladder_hw_test.rs"]
mod a2_ladder_hw_test;

#[cfg(all(test, target_os = "macos"))]
#[path = "device_naming_hw_test.rs"]
mod device_naming_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "genus_hw_test.rs"]
mod genus_hw_test;

#[cfg(all(
    test,
    target_os = "macos",
    feature = "run",
    feature = "mir-clif",
    feature = "test-device"
))]
#[path = "record_field_hw_test.rs"]
mod record_field_hw_test;

#[cfg(test)]
#[path = "record_field_msl_test.rs"]
mod record_field_msl_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "scalar_return_hw_test.rs"]
mod scalar_return_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "device_function_floor_hw_test.rs"]
mod device_function_floor_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "packed_vec3_hw_test.rs"]
mod packed_vec3_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "device_function_range_hw_test.rs"]
mod device_function_range_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "lifted_select_hw_test.rs"]
mod lifted_select_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "tuple_return_hw_test.rs"]
mod tuple_return_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "fused_matmul_mean_hw_test.rs"]
mod fused_matmul_mean_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "training_adjoint_hw_test.rs"]
mod training_adjoint_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "cross_entropy_adjoint_hw_test.rs"]
mod cross_entropy_adjoint_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "gt13_adjoint_numeric_hw_test.rs"]
mod gt13_adjoint_numeric_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "device_lowering_gaps_hw_test.rs"]
mod device_lowering_gaps_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "f64_cpu_test.rs"]
mod f64_cpu_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "lane_copy_hw_test.rs"]
mod lane_copy_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "kernel_import_helper_hw_test.rs"]
mod kernel_import_helper_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "lane_local_tensor_hw_test.rs"]
mod lane_local_tensor_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "hand_wired_fault_hw_test.rs"]
mod hand_wired_fault_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "grid_reduce_hw_test.rs"]
mod grid_reduce_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "nested_reduce_hw_test.rs"]
mod nested_reduce_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "scan_hw_test.rs"]
mod scan_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "vector_expr_test.rs"]
mod vector_expr_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "vector_param_test.rs"]
mod vector_param_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "vector_cells_test.rs"]
mod vector_cells_test;

#[cfg(all(feature = "run", test))]
#[path = "rope_plan_runtime_test.rs"]
mod rope_plan_runtime_test;

#[cfg(all(feature = "run", test))]
#[path = "carried_reduce_hw_test.rs"]
mod carried_reduce_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "generic_class_param_runtime_test.rs"]
mod generic_class_param_runtime_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "rope_runtime_test.rs"]
mod rope_runtime_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "attention_hw_test.rs"]
mod attention_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "vector_param_hw_test.rs"]
mod vector_param_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "partition_shared_hw_test.rs"]
mod partition_shared_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "partition_shared_stats_test.rs"]
mod partition_shared_stats_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "reduce_int_hw_test.rs"]
mod reduce_int_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "index_fault_hw_test.rs"]
mod index_fault_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "single_lane_index_fault_hw_test.rs"]
mod single_lane_index_fault_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "kernel_throw_hw_test.rs"]
mod kernel_throw_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "kernel_get_set_hw_test.rs"]
mod kernel_get_set_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "c4_get_default_hw_test.rs"]
mod c4_get_default_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "rank1_lane_singleton_test.rs"]
pub(in crate::package::device) mod rank1_lane_singleton_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "lane_domain_hw_test.rs"]
mod lane_domain_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "runtime_elementwise_hw_test.rs"]
mod runtime_elementwise_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "rank1_lane_hw_test.rs"]
mod rank1_lane_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "shift_view_hw_test.rs"]
mod shift_view_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "size_value_hw_test.rs"]
mod size_value_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "constant_index_hw_test.rs"]
mod constant_index_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "k_for_range_hw_test.rs"]
mod k_for_range_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "loop_carry_hw_test.rs"]
mod loop_carry_hw_test;

#[cfg(test)]
#[path = "amd_transport_test.rs"]
mod amd_transport_test;

#[cfg(test)]
#[path = "cuda_transport_hw_test.rs"]
mod cuda_transport_hw_test;

#[cfg(all(test, target_os = "macos"))]
#[path = "metal_transport_hw_test.rs"]
mod metal_transport_hw_test;

#[cfg(all(
    test,
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif"
))]
#[path = "cuda_matmul_runtime_hw_test.rs"]
mod cuda_matmul_runtime_hw_test;

#[cfg(all(
    test,
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif"
))]
#[path = "cuda_training_rungs_hw_test.rs"]
mod cuda_training_rungs_hw_test;

#[cfg(all(
    test,
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif",
    feature = "test-device"
))]
#[path = "cuda_run_route_hw_test.rs"]
mod cuda_run_route_hw_test;

#[cfg(all(
    test,
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif",
    feature = "test-device"
))]
#[path = "class_bundle_hw_test.rs"]
mod class_bundle_hw_test;

#[cfg(all(
    test,
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif"
))]
#[path = "amd_run_route_hw_test.rs"]
mod amd_run_route_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "kir_product_provider_test.rs"]
mod kir_product_provider_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "host_copy_into_device_residency_test.rs"]
mod host_copy_into_device_residency_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "runtime_elementwise_cpu_test.rs"]
mod runtime_elementwise_cpu_test;

#[cfg(all(
    test,
    feature = "run",
    feature = "device-runtime",
    feature = "mir-clif"
))]
#[path = "runtime_extent_gaps_test.rs"]
mod runtime_extent_gaps_test;

#[cfg(all(test, feature = "run", feature = "mir-clif", feature = "test-device"))]
#[path = "rank_two_shifted_read_test.rs"]
mod rank_two_shifted_read_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "lane_extrema_hw_test.rs"]
mod lane_extrema_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "lane_inner_loop_hw_test.rs"]
mod lane_inner_loop_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "group_softmax_hw_test.rs"]
mod group_softmax_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "single_lane_hw_test.rs"]
mod single_lane_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "lockstep_span_hw_test.rs"]
mod lockstep_span_hw_test;

#[cfg(all(test, feature = "run", feature = "mir-clif"))]
#[path = "lane_permutation_hw_test.rs"]
mod lane_permutation_hw_test;

#[cfg(all(test, target_os = "macos", feature = "run", feature = "mir-clif"))]
#[path = "shared_gemv_hw_test.rs"]
mod shared_gemv_hw_test;

#[cfg(all(
    test,
    target_os = "macos",
    feature = "run",
    feature = "mir-metal",
    feature = "mir-clif"
))]
#[path = "metal_kir_only_test.rs"]
mod metal_kir_only_test;

#[cfg(all(test, feature = "run", feature = "device", feature = "mir-clif"))]
#[path = "cuda_kir_only_test.rs"]
mod cuda_kir_only_test;

#[cfg(test)]
#[path = "amd_kir_only_test.rs"]
mod amd_kir_only_test;

#[cfg(test)]
#[path = "amd_inventory_test.rs"]
mod amd_inventory_test;

#[cfg(all(test, feature = "device-runtime"))]
#[path = "inventory_refusal_row_test.rs"]
mod inventory_refusal_row_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "cpu_kir_only_test.rs"]
mod cpu_kir_only_test;

#[cfg(all(test, feature = "run", feature = "device", feature = "mir-clif"))]
#[path = "cuda_spanned_gemv_test.rs"]
mod cuda_spanned_gemv_test;

#[cfg(all(test, feature = "run", feature = "device", feature = "mir-clif"))]
#[path = "cuda_spanned_inferentia_test.rs"]
mod cuda_spanned_inferentia_test;

#[cfg(all(test, feature = "run", feature = "device", feature = "mir-clif"))]
#[path = "cuda_spanned_lane_test.rs"]
mod cuda_spanned_lane_test;

#[cfg(all(test, feature = "run", feature = "device", feature = "mir-clif"))]
#[path = "cuda_spanned_transposed_gemv_test.rs"]
mod cuda_spanned_transposed_gemv_test;
