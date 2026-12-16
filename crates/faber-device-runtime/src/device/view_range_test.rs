//! Bounded byte ranges of a backing.
//!
//! A contiguous view binds its own byte range of its backing: the whole
//! backing uploads once (every view of it shares one residency slot), and a
//! launch binds `byte_offset` plus a counted span of that one buffer. OV-1
//! compares those ranges, not the whole backings. A view with no byte range
//! (non-contiguous) or one that starts off the 16-byte binding alignment is
//! refused by name before any upload or launch — except a read-only
//! non-contiguous view, which is materialized into a contiguous copy and
//! bound whole, since a launch only reads it.
//!
//! The fake-driver tests run against `MetalRuntime<FakeMetalDriver>`, which
//! validates every binding against its allocation; `metal` runs the same
//! views on a real device when one is present.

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

fn tensor_of(values: &[f64], shape: Vec<i64>) -> Rc<RefCell<TensorValue>> {
    let data = values.iter().map(|value| Value::Float(*value)).collect();
    Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, shape).expect("tensor"),
    ))
}

fn view_of(
    base: &Rc<RefCell<TensorValue>>,
    shape: Vec<i64>,
    strides: Vec<isize>,
    offset: isize,
) -> Rc<RefCell<TensorValue>> {
    Rc::new(RefCell::new(
        base.borrow().view(shape, strides, offset).expect("view"),
    ))
}

/// Dispatch `k(first, second, out)`, then flush; returns the dispatch result
/// and the number of command buffers submitted (0 = nothing was launched).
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

fn arg<'a>(error: &'a RunnerError, name: &str) -> Option<&'a str> {
    error
        .args
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

const F32: ElementKind = ElementKind {
    scalar: ScalarKind::F32,
    lanes: None,
};

/// A refused view reports its refusal class before any upload or launch.
fn assert_refused(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    view: &Rc<RefCell<TensorValue>>,
    expectation: &str,
) -> RunnerError {
    let second = tensor_of(&[1.0; 4], vec![4]);
    let out = tensor_of(&[0.0; 4], vec![4]);
    let (result, submits) = call(dispatcher, [view, &second, &out]);
    let error = result.expect_err(expectation);
    assert_eq!(submits, 0, "no launch");
    assert_eq!(dispatcher.borrow().transfers().uploads, 0, "no upload");
    error
}

#[test]
fn two_views_of_one_backing_bind_their_ranges_of_one_upload() {
    let d = dispatcher();
    let base = tensor_of(&(0..16).map(f64::from).collect::<Vec<_>>(), vec![16]);
    // Elements 4..8 and 8..12: byte ranges 16..32 and 32..48 of one buffer.
    let first = view_of(&base, vec![4], vec![1], 4);
    let second = view_of(&base, vec![4], vec![1], 8);

    let (a, a_offset, a_span) = d
        .borrow_mut()
        .bind_tensor(&first, F32, Span::default())
        .expect("first range binds");
    let (b, b_offset, b_span) = d
        .borrow_mut()
        .bind_tensor(&second, F32, Span::default())
        .expect("second range binds");
    assert_eq!(a, b, "one buffer");
    assert_eq!((a_offset, a_span), (16, 16));
    assert_eq!((b_offset, b_span), (32, 16));
    let stats = d.borrow().transfers();
    assert_eq!(stats.uploads, 1, "the second view does not upload again");
    assert_eq!(stats.uploaded_bytes, 64, "the whole backing, once");
}

#[test]
fn a_view_launches_on_its_range_and_the_backing_uploads_once() {
    let d = dispatcher();
    let base = tensor_of(&(0..16).map(f64::from).collect::<Vec<_>>(), vec![16]);
    let first = view_of(&base, vec![4], vec![1], 4);
    let second = view_of(&base, vec![4], vec![1], 8);
    let out = tensor_of(&[0.0; 4], vec![4]);
    // The fake driver refuses a binding that ends past its allocation, so a
    // launch that passed the offset with the backing's whole span would fail.
    let (result, submits) = call(&d, [&first, &second, &out]);
    result.expect("two ranges of one backing launch");
    assert_eq!(submits, 1);
    let stats = d.borrow().transfers();
    assert_eq!(stats.uploads, 2, "the backing once, the output tensor once");
}

#[test]
fn a_view_that_reaches_the_end_of_its_backing_binds() {
    let d = dispatcher();
    let base = tensor_of(&[0.0; 16], vec![16]);
    let tail = view_of(&base, vec![4], vec![1], 12);
    let (_, offset, span) = d
        .borrow_mut()
        .bind_tensor(&tail, F32, Span::default())
        .expect("the last four elements bind");
    assert_eq!((offset, span), (48, 16));
}

#[test]
fn a_multi_row_range_binds_its_counted_span() {
    let d = dispatcher();
    let packed = tensor_of(&[0.0; 32], vec![4, 8]);
    // Three contiguous rows out of four, at element 8: the weight range.
    let view = view_of(&packed, vec![3, 8], vec![8, 1], 8);
    let (_, offset, span) = d
        .borrow_mut()
        .bind_tensor(&view, F32, Span::default())
        .expect("a contiguous row range binds");
    assert_eq!((offset, span), (32, 96));
}

#[test]
fn a_view_off_the_binding_alignment_is_refused_by_name() {
    let d = dispatcher();
    let capacity = tensor_of(&[0.0; 16], vec![16]);
    // Element 2 is byte 8: not a multiple of the 16-byte binding alignment.
    let view = view_of(&capacity, vec![6], vec![1], 2);
    let error = assert_refused(&d, &view, "a misaligned range must be refused");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(arg(&error, "offset_bytes"), Some("8"));
    assert_eq!(arg(&error, "binding_alignment"), Some("16"));
}

#[test]
fn a_non_contiguous_view_without_a_read_binding_is_refused() {
    let d = dispatcher();
    let base = tensor_of(&[0.0; 16], vec![4, 4]);
    let view = view_of(&base, vec![4, 4], vec![1, 4], 0);
    let error = d
        .borrow_mut()
        .bind_tensor(&view, F32, Span::default())
        .expect_err("a strided view without a read binding must be refused");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(d.borrow().transfers().uploads, 0, "no upload");
    assert_eq!(
        d.borrow().runtime_stats().command_submit_count,
        0,
        "no submit"
    );
}

#[test]
fn a_read_only_non_contiguous_view_materializes_and_launches() {
    let d = dispatcher();
    let base = tensor_of(&(0..8).map(f64::from).collect::<Vec<_>>(), vec![8]);
    // Stride 2 over a shape of 4: non-contiguous, but the resource's own shape.
    let view = view_of(&base, vec![4], vec![2], 0);
    let second = tensor_of(&[1.0; 4], vec![4]);
    let out = tensor_of(&[0.0; 4], vec![4]);
    let (result, submits) = call(&d, [&view, &second, &out]);
    result.expect("a read-only non-contiguous view materializes and launches");
    assert_eq!(submits, 1, "the materialized copy launches");
    // One upload per distinct backing: the materialized copy, `second`, and `out`.
    assert_eq!(d.borrow().transfers().uploads, 3);
}

#[test]
fn repeated_strided_reads_release_the_copies_without_flushing() {
    let d = dispatcher();
    let base = tensor_of(&(0..8).map(f64::from).collect::<Vec<_>>(), vec![8]);
    let view = view_of(&base, vec![4], vec![2], 0);
    let out = tensor_of(&[0.0; 4], vec![4]);
    let mut d = d.borrow_mut();
    let mut args = [&view, &view, &out].map(|t| Value::Tensor(Rc::clone(t)));
    for call in 1..=3 {
        d.dispatch(K, &mut args, Span::default())
            .expect("two overlapping strided reads launch");
        let (token, current) = out.borrow().device_residency().expect("device output");
        assert!(current);
        d.make_host_current(token, 0..4)
            .expect("settle by reading the output");
        let stats = d.runtime_stats();
        assert_eq!(stats.command_submit_count, call);
        assert_eq!(
            stats.live_buffers, 3,
            "only this call's copies and the output remain"
        );
    }
}

#[test]
fn a_writable_non_contiguous_view_is_still_refused() {
    let d = dispatcher();
    let base = tensor_of(&[0.0; 8], vec![8]);
    // Stride 2 over a shape of 4: non-contiguous, in the written slot.
    let view = view_of(&base, vec![4], vec![2], 0);
    let first = tensor_of(&[1.0; 4], vec![4]);
    let second = tensor_of(&[2.0; 4], vec![4]);
    let (result, submits) = call(&d, [&first, &second, &view]);
    let error = result.expect_err("a writable non-contiguous view must stay refused");
    assert_eq!(submits, 0, "no launch");
    // The two read arguments bind and upload before the written slot refuses;
    // earlier device work is not rolled back.
    assert_eq!(d.borrow().transfers().uploads, 2);
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED_NOT_YET);
}

/// OV-1 over bound ranges: `k(read, read, write)` on views of one backing.
#[test]
fn ov_disjoint_ranges_of_one_backing_launch_even_when_one_is_written() {
    let d = dispatcher();
    let base = tensor_of(&(0..16).map(f64::from).collect::<Vec<_>>(), vec![16]);
    let first = view_of(&base, vec![4], vec![1], 0);
    let second = view_of(&base, vec![4], vec![1], 4);
    let out = view_of(&base, vec![4], vec![1], 8);
    let (result, submits) = call(&d, [&first, &second, &out]);
    result.expect("disjoint ranges of one backing launch");
    assert_eq!(submits, 1);
    assert_eq!(d.borrow().transfers().uploads, 1, "one backing, one upload");
}

#[test]
fn ov_overlapping_ranges_of_one_backing_are_refused_before_any_upload() {
    let d = dispatcher();
    let base = tensor_of(&(0..16).map(f64::from).collect::<Vec<_>>(), vec![16]);
    let first = view_of(&base, vec![4], vec![1], 0);
    let second = view_of(&base, vec![4], vec![1], 4);
    // Elements 3..7 share element 3 with the first range and 4..7 with the
    // second.
    let out = view_of(&base, vec![4], vec![1], 3);
    let (result, submits) = call(&d, [&first, &second, &out]);
    let error = result.expect_err("a written range overlapping a read range");
    assert_eq!(error.issue, E_INVALID_ARGS);
    assert_eq!(arg(&error, "argument"), Some("0"));
    assert_eq!(arg(&error, "overlapping_argument"), Some("2"));
    assert_eq!(submits, 0, "no launch");
    assert_eq!(d.borrow().transfers().uploads, 0, "no upload");
}

#[test]
fn ov_adjacent_ranges_do_not_overlap() {
    let d = dispatcher();
    let base = tensor_of(&(0..16).map(f64::from).collect::<Vec<_>>(), vec![16]);
    let first = view_of(&base, vec![4], vec![1], 4);
    let second = view_of(&base, vec![4], vec![1], 0);
    // Elements 8..12 touch no byte of 4..8 or 0..4.
    let out = view_of(&base, vec![4], vec![1], 8);
    let (result, _) = call(&d, [&first, &second, &out]);
    result.expect("ranges that only touch are disjoint");
}

/// Real Metal: the same views on a device, with the kernel's result read back
/// from the written range of the one backing.
mod metal {
    use super::*;
    use crate::system_registry::system_device_registry;

    const ADD_MSL: &str = r"
#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* a [[buffer(0)]],
              device const float* b [[buffer(1)]],
              device float* o [[buffer(2)]],
              uint i [[thread_position_in_grid]]) {
    // The grid rounds up to a whole workgroup: the range is four elements.
    if (i >= 4) { return; }
    o[i] = a[i] + b[i];
}
";

    #[test]
    fn two_disjoint_written_views_read_device_values_on_metal() {
        let mut registry = system_device_registry();
        let Ok(session) = DeviceSession::open(
            &mut registry,
            DeviceSelection::Auto,
            MemoryBudget::new(1 << 30),
        ) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let mut types = TypeTable::new();
        let mut kernel = unit(&mut types);
        kernel.resources[1].access = MirKernelResourceAccess::Write;
        kernel.resources[1].buffer.role = BufferRole::Output;
        let source = r"
#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* a [[buffer(0)]],
              device float* b [[buffer(1)]], device float* c [[buffer(2)]],
              uint i [[thread_position_in_grid]]) {
    if (i >= 4) { return; }
    b[i] = a[i] + 100.0;
    c[i] = a[i] + 200.0;
}
";
        let d =
            SessionKernelDispatcher::new(session, source.as_bytes().to_vec(), vec![kernel], &types)
                .expect("dispatcher");
        let input = tensor_of(&[1.0, 2.0, 3.0, 4.0], vec![4]);
        let base = tensor_of(&[0.0; 16], vec![16]);
        let first = view_of(&base, vec![4], vec![1], 0);
        let second = view_of(&base, vec![4], vec![1], 4);
        call(&d, [&input, &first, &second]).0.expect("dispatch");
        for (view, add) in [(&first, 100.0), (&second, 200.0)] {
            let view = view.borrow();
            for i in 0..4 {
                assert_eq!(
                    view.read_physical(view.offset as usize + i),
                    Some(Value::Float(i as f64 + 1.0 + add))
                );
            }
        }
    }

    #[test]
    fn ranges_of_one_uploaded_backing_run_on_metal() {
        let mut registry = system_device_registry();
        let Ok(session) = DeviceSession::open(
            &mut registry,
            DeviceSelection::Auto,
            MemoryBudget::new(1 << 30),
        ) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let mut types = TypeTable::new();
        let kernels = vec![unit(&mut types)];
        let d = SessionKernelDispatcher::new(session, ADD_MSL.as_bytes().to_vec(), kernels, &types)
            .expect("dispatcher over real Metal");

        let base = tensor_of(&(0..64).map(f64::from).collect::<Vec<_>>(), vec![64]);
        // Elements 16..20 and 32..36 are read, 48..52 is written: byte
        // offsets 64, 128 and 192 of one buffer.
        let first = view_of(&base, vec![4], vec![1], 16);
        let second = view_of(&base, vec![4], vec![1], 32);
        let out = view_of(&base, vec![4], vec![1], 48);
        let (result, _) = call(&d, [&first, &second, &out]);
        result.expect("dispatch over three ranges of one backing");

        let token = base.borrow().device_residency().expect("resident").0;
        let hook: ResidencyHook = d.clone();
        hook.borrow_mut()
            .make_host_current(token, ElementRange { start: 0, end: 64 })
            .expect("download");

        let data = base.borrow().data.clone();
        for i in 0..64_usize {
            let expected = if (48..52).contains(&i) {
                // a[j] + b[j] = (16 + j) + (32 + j)
                (48 + 2 * (i - 48)) as f64
            } else {
                i as f64
            };
            assert_eq!(data.get(i), Some(Value::Float(expected)), "element {i}");
        }
        let stats = d.borrow().transfers();
        assert_eq!(stats.uploads, 1, "one upload of the backing, three ranges");
        assert_eq!(stats.uploaded_bytes, 64 * 4);
    }
}

#[test]
#[cfg(target_endian = "little")]
fn typed_f32_upload_has_no_host_staging() {
    let d = dispatcher();
    let tensor = Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(DenseStorage::F32(vec![1.0, -2.0, 3.5, 4.0]), vec![4])
            .expect("typed tensor"),
    ));
    d.borrow_mut()
        .bind_tensor(&tensor, F32, Span::default())
        .expect("upload");
    let d = d.borrow();
    assert_eq!(d.transfers().typed_uploads, 1);
    assert_eq!(d.transfers().downloads, 0);
    assert_eq!(d.receipt().peak_host_transfer_staging_bytes, 0);
}

#[test]
fn output_spare_is_reserved_once_per_size_and_layout() {
    let d = dispatcher();
    let mut d = d.borrow_mut();
    let before = d.runtime_stats().buffer_alloc_count;
    d.reserve_output_spare(16, &Layout::replica(), Span::default())
        .expect("first spare");
    let first = d.runtime_stats().buffer_alloc_count;
    assert_eq!(first, before + 1);
    d.reserve_output_spare(16, &Layout::replica(), Span::default())
        .expect("repeated spare");
    assert_eq!(d.runtime_stats().buffer_alloc_count, first);
    d.reserve_output_spare(32, &Layout::replica(), Span::default())
        .expect("other size");
    assert_eq!(d.runtime_stats().buffer_alloc_count, first + 1);
    let forced = Layout::Replica {
        forced_by: Some("other binding".to_owned()),
    };
    d.reserve_output_spare(16, &forced, Span::default())
        .expect("other layout");
    assert!(d.output_spares.contains(&(16, forced.clone())));
    assert_eq!(d.output_spares.len(), 3);
    d.reserve_output_spare(16, &forced, Span::default())
        .expect("repeated other layout");
    assert_eq!(d.output_spares.len(), 3);
}
