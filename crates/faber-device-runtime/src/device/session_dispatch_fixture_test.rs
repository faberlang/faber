use super::*;
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;

pub(super) fn unit(function: MirFunctionId, entry: &str, types: &mut TypeTable) -> KernelUnit {
    use MirKernelResourceAccess::{Read, Write};
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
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

/// One read tensor and two fresh gradient outputs: a `[4]` tensor slot and a
/// rank-0 scalar slot, each on its own Write resource (the multi-output ABI).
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

/// One read resource and one rank-0 Write resource: a single launch over one
/// fresh tensor, plus a delivery-point scalar read.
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

#[test]
fn receipt_keeps_the_scalar_write_at_binding_two() {
    let mut types = TypeTable::new();
    let unit = receipt_unit(MirFunctionId(0), "receipt", &mut types);
    assert_eq!(unit.resources.len(), 2);
    assert_eq!(unit.resources[0].binding.group, 0);
    assert_eq!(unit.resources[0].binding.binding, 0);
    assert_eq!(unit.resources[0].access, MirKernelResourceAccess::Read);
    assert_eq!(unit.resources[1].binding.group, 0);
    assert_eq!(unit.resources[1].binding.binding, 2);
    assert_eq!(unit.resources[1].access, MirKernelResourceAccess::Write);
    assert_eq!(unit.resources[1].version.shape, Some(Vec::new()));
}
