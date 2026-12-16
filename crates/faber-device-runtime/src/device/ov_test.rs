//! OV-1: per-launch overlap check for the `noalias` binding contract. A
//! written binding that overlaps any other binding on the same backing
//! storage fails closed with `E_INVALID_ARGS` before any upload or launch.
//! Driven against `MetalRuntime<FakeMetalDriver>`.

use super::*;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;

const K: MirFunctionId = MirFunctionId(1);

fn session() -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(FakeMetalDriver::with_devices(
        vec![MetalDeviceInfo {
            name: "fake metal".into(),
            registry_id: 77,
            api_total_bytes: 96_000_000,
            max_threads_per_workgroup: 768,
            workgroup_shared_memory_min_bytes: 24_576,
            workgroup_shared_memory_max_bytes: 24_576,
            collective_width: 16,
            unified_memory: false,
            macos_major: 0,
            apple_gpu_family: 0,
        }],
    ))));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .expect("fake metal session")
}

/// Kernel `k(read, read, write)`: three tensor resources, the last written.
fn unit(types: &mut TypeTable) -> KernelUnit {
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
        function: K,
        entry: "k".to_owned(),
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

fn dispatcher() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![unit(&mut types)];
    SessionKernelDispatcher::new(session(), b"kernel void k() {}".to_vec(), kernels, &types)
        .expect("dispatcher")
}

fn tensor(values: [f64; 4]) -> Rc<RefCell<TensorValue>> {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, vec![4]).expect("tensor"),
    ))
}

/// Dispatch `k(args)`, then flush; returns the dispatch result and the
/// number of command buffers submitted (0 = nothing was launched).
fn call(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    args: [&Rc<RefCell<TensorValue>>; 3],
) -> (Result<Option<Value>, RunnerError>, u64) {
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = args.map(|t| Value::Tensor(Rc::clone(t)));
    let result = hook.borrow_mut().dispatch(K, &mut args, Span::default());
    dispatcher.borrow_mut().flush().expect("flush");
    let submits = dispatcher.borrow().runtime_stats().command_submit_count;
    (result, submits)
}

#[test]
fn ov_two_different_tensors_one_written_launches() {
    let d = dispatcher();
    let (a, b, c) = (tensor([1.0; 4]), tensor([2.0; 4]), tensor([3.0; 4]));
    let (result, submits) = call(&d, [&a, &b, &c]);
    result.expect("distinct backings launch");
    assert_eq!(submits, 1);
}

#[test]
fn ov_same_tensor_read_and_written_is_refused_without_launch_or_upload() {
    let d = dispatcher();
    let (a, b) = (tensor([1.0; 4]), tensor([2.0; 4]));
    let (result, submits) = call(&d, [&a, &b, &a]);
    let error = result.expect_err("read + mut of one tensor must be refused");
    assert_eq!(error.issue, E_INVALID_ARGS);
    let arg = |name: &str| {
        error
            .args
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    };
    assert_eq!(arg("kernel"), Some("k"));
    assert_eq!(arg("argument"), Some("0"));
    assert_eq!(arg("overlapping_argument"), Some("2"));
    assert_eq!(submits, 0, "no launch");
    assert_eq!(d.borrow().transfers().uploads, 0, "no upload");
}

#[test]
fn ov_view_and_base_one_written_is_refused() {
    let d = dispatcher();
    let (a, b) = (tensor([1.0; 4]), tensor([2.0; 4]));
    let view = Rc::new(RefCell::new(
        a.borrow().view(vec![4], vec![1], 0).expect("view"),
    ));
    let (result, submits) = call(&d, [&a, &b, &view]);
    assert_eq!(
        result.expect_err("view of a written base").issue,
        E_INVALID_ARGS
    );
    assert_eq!(submits, 0);
    assert_eq!(d.borrow().transfers().uploads, 0);
}

#[test]
fn ov_one_tensor_read_twice_nothing_written_launches() {
    let d = dispatcher();
    let (a, out) = (tensor([1.0; 4]), tensor([3.0; 4]));
    // Slot 2 is the kernel's write resource, bound to `out`; `a` is only read.
    let (result, submits) = call(&d, [&a, &a, &out]);
    result.expect("two reads of one backing launch");
    assert_eq!(submits, 1);
}

#[test]
fn ov_distinct_tensor_values_sharing_one_backing_are_refused() {
    let d = dispatcher();
    let (a, b) = (tensor([1.0; 4]), tensor([2.0; 4]));
    // A second TensorValue over the same `data` Rc with its own residency slot.
    let twin = tensor([9.0; 4]);
    twin.borrow_mut().data = std::sync::Arc::clone(&a.borrow().data);
    let (result, submits) = call(&d, [&a, &b, &twin]);
    assert_eq!(
        result.expect_err("shared backing, one written").issue,
        E_INVALID_ARGS
    );
    assert_eq!(submits, 0);
    assert_eq!(d.borrow().transfers().uploads, 0);
}
