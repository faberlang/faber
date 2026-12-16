//! Exercise production submission through a recording Driver API, without
//! libcuda or a GPU. Only discovery/module loading/device allocation are seeded;
//! upload, launch, download, event creation, and waits use the real driver paths.

use super::*;
use crate::driver::BufferBinding;
use crate::runtime::CudaRuntime;
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::error::E_INVALID_ARGS;
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use radix_device_core::runtime::{
    Arg, DeviceRuntime, InlineWord, LaunchGeometry, ModuleId, ModuleSource, PartitionBinding,
    PartitionOperation, ReadbackToken,
};
use radix_device_core::stream::{Ring, StreamHostInputs, stream_lanes};
use std::cell::RefCell;
use std::collections::BTreeSet;

const MODULE: HandleId = HandleId(1);
const INPUT: HandleId = HandleId(2);
const OUTPUT: HandleId = HandleId(3);
const INDEPENDENT: HandleId = HandleId(4);
const INPUT_PTR: CuDevicePtr = 0x1000;
const OUTPUT_PTR: CuDevicePtr = 0x2000;
const INDEPENDENT_PTR: CuDevicePtr = 0x3000;
const BULK: HandleId = HandleId(5);
const BULK_PTR: CuDevicePtr = 0x5000;
const BULK_LEN: usize = 1 << 20;
const ALLOCATED_PTR: CuDevicePtr = 0x4000;
const TRANSFER: usize = 0x100;
const ENTRY: &str = "produce";

#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    Upload(CuDevicePtr, Vec<u8>, usize),
    Record(usize, usize),
    Wait(usize, usize, u32),
    Launch(Vec<CuDevicePtr>, usize),
    Download(CuDevicePtr, usize, usize),
    Memset(CuDevicePtr, usize, usize),
    ContextSync,
    PeerCopy,
    Destroy(usize),
    Unexpected,
}

#[derive(Default)]
struct RecordingApi {
    calls: Vec<Call>,
    contexts: Vec<usize>,
    fail_context: bool,
    // Back the driver's pinned-memory accesses with real, owned host memory.
    pinned: BTreeMap<usize, Box<[u8]>>,
    host_allocations: usize,
    next_event: usize,
    next_allocation: u64,
    uploads: usize,
    fail_upload_at: Option<usize>,
    fail_timing: bool,
    event_flags: Vec<u32>,
    elapsed_calls: usize,
    elapsed_pairs: Vec<(usize, usize)>,
    fail_wait: bool,
}

thread_local! {
    // Each test has its own API state even when the test harness runs in parallel.
    static RECORDING: RefCell<RecordingApi> = RefCell::new(RecordingApi::default());
}

fn trace() -> Vec<Call> {
    RECORDING.with_borrow(|api| api.calls.clone())
}

/// Sum of the pinned host bytes the driver currently owns through the API.
fn live_pinned_bytes() -> usize {
    RECORDING.with_borrow(|api| api.pinned.values().map(|bytes| bytes.len()).sum())
}

fn clear_trace() {
    RECORDING.with_borrow_mut(|api| api.calls.clear());
}

// Unused API entries are typed, fail-closed functions, not transmuted pointers.
// Recording an unexpected call also catches an accidental host synchronization.
macro_rules! unexpected {
    ($($ty:ty),* $(,)?) => {{
        unsafe extern "C" fn call($(_: $ty),*) -> CuResult {
            RECORDING.with_borrow_mut(|api| api.calls.push(Call::Unexpected));
            CUDA_ERROR_INVALID_VALUE
        }
        call
    }};
}

unsafe extern "C" fn context_current(context: *mut c_void) -> CuResult {
    RECORDING.with_borrow_mut(|api| {
        api.contexts.push(context as usize);
        if api.fail_context {
            CUDA_ERROR_INVALID_CONTEXT
        } else {
            CUDA_SUCCESS
        }
    })
}

unsafe extern "C" fn release_device(_: CuDevice) -> CuResult {
    CUDA_SUCCESS
}

unsafe extern "C" fn release_pointer(_: *mut c_void) -> CuResult {
    CUDA_SUCCESS
}

unsafe extern "C" fn release_device_memory(_: CuDevicePtr) -> CuResult {
    CUDA_SUCCESS
}

unsafe extern "C" fn host_alloc(out: *mut *mut c_void, len: usize, _: u32) -> CuResult {
    let mut bytes = vec![0_u8; len].into_boxed_slice();
    let pointer = bytes.as_mut_ptr().cast::<c_void>();
    RECORDING.with_borrow_mut(|api| {
        api.host_allocations += 1;
        api.pinned.insert(pointer as usize, bytes);
    });
    // SAFETY: the production caller provides a valid out-pointer. The box stays
    // owned by the recording API until the matching host_free call.
    unsafe { out.write(pointer) };
    CUDA_SUCCESS
}

unsafe extern "C" fn host_free(pointer: *mut c_void) -> CuResult {
    RECORDING.with_borrow_mut(|api| api.pinned.remove(&(pointer as usize)));
    CUDA_SUCCESS
}

unsafe extern "C" fn upload(
    pointer: CuDevicePtr,
    source: *const c_void,
    len: usize,
    stream: CuStream,
) -> CuResult {
    // SAFETY: write_async passes a staging slot valid for len bytes; capture
    // those bytes while the slot is live, just as CUDA consumes the parameters.
    let bytes = unsafe { std::slice::from_raw_parts(source.cast::<u8>(), len) }.to_vec();
    let fail = RECORDING.with_borrow_mut(|api| {
        api.calls
            .push(Call::Upload(pointer, bytes, stream as usize));
        api.uploads += 1;
        api.fail_upload_at == Some(api.uploads)
    });
    if fail {
        CUDA_ERROR_INVALID_VALUE
    } else {
        CUDA_SUCCESS
    }
}

unsafe extern "C" fn allocate(out: *mut CuDevicePtr, _: usize) -> CuResult {
    // Each live allocation gets its own address, so a trace shows which
    // buffer an upload, a launch, or a download uses. The first allocation
    // keeps the fixture's fixed pointer for the pre-existing traces.
    let pointer = RECORDING.with_borrow_mut(|api| {
        api.next_allocation += 1;
        if api.next_allocation == 1 {
            ALLOCATED_PTR
        } else {
            ALLOCATED_PTR + api.next_allocation * 0x200
        }
    });
    // SAFETY: the production caller provides a valid out-pointer.
    unsafe { out.write(pointer) };
    CUDA_SUCCESS
}

unsafe extern "C" fn memset(pointer: CuDevicePtr, _: u8, len: usize, stream: CuStream) -> CuResult {
    RECORDING.with_borrow_mut(|api| {
        api.calls.push(Call::Memset(pointer, len, stream as usize));
    });
    CUDA_SUCCESS
}

unsafe extern "C" fn download(
    _: *mut c_void,
    pointer: CuDevicePtr,
    len: usize,
    stream: CuStream,
) -> CuResult {
    RECORDING.with_borrow_mut(|api| {
        api.calls
            .push(Call::Download(pointer, len, stream as usize));
    });
    CUDA_SUCCESS
}

unsafe extern "C" fn launch(
    _: *mut c_void,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    stream: CuStream,
    params: *mut *mut c_void,
    _: *mut *mut c_void,
) -> CuResult {
    // SAFETY: this fixture's seeded signature has exactly two u64 pointer
    // parameters; production launch keeps both values and their pointers live.
    let pointers = unsafe {
        vec![
            (*params).cast::<CuDevicePtr>().read(),
            (*params.add(1)).cast::<CuDevicePtr>().read(),
        ]
    };
    RECORDING.with_borrow_mut(|api| {
        api.calls.push(Call::Launch(pointers, stream as usize));
    });
    CUDA_SUCCESS
}

unsafe extern "C" fn event_create(out: *mut CuEvent, flags: u32) -> CuResult {
    RECORDING.with_borrow_mut(|api| {
        api.event_flags.push(flags);
        if api.fail_timing && flags == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        api.next_event += 1;
        // SAFETY: valid out-pointer from the production event helper. Event
        // tokens are unique opaque addresses and are never dereferenced.
        unsafe { out.write(std::ptr::without_provenance_mut(api.next_event)) };
        CUDA_SUCCESS
    })
}

unsafe extern "C" fn event_elapsed(out: *mut f32, start: CuEvent, end: CuEvent) -> CuResult {
    RECORDING.with_borrow_mut(|api| {
        assert!(!api.calls.contains(&Call::Destroy(start as usize)));
        assert!(!api.calls.contains(&Call::Destroy(end as usize)));
        api.elapsed_calls += 1;
        api.elapsed_pairs.push((start as usize, end as usize));
    });
    // SAFETY: CUDA supplies a valid result pointer.
    unsafe { out.write(0.001) };
    CUDA_SUCCESS
}

unsafe extern "C" fn event_record(event: CuEvent, stream: CuStream) -> CuResult {
    RECORDING.with_borrow_mut(|api| {
        api.calls
            .push(Call::Record(event as usize, stream as usize));
    });
    CUDA_SUCCESS
}

unsafe extern "C" fn event_synchronize(_: CuEvent) -> CuResult {
    CUDA_SUCCESS
}

unsafe extern "C" fn context_synchronize() -> CuResult {
    // Recorded rather than unexpected: a blocking read makes exactly one, and
    // the exact-trace assertions still catch one appearing where it should not.
    RECORDING.with_borrow_mut(|api| api.calls.push(Call::ContextSync));
    CUDA_SUCCESS
}

unsafe extern "C" fn destroy_event(event: CuEvent) -> CuResult {
    RECORDING.with_borrow_mut(|api| api.calls.push(Call::Destroy(event as usize)));
    CUDA_SUCCESS
}

unsafe extern "C" fn wait_event(stream: CuStream, event: CuEvent, flags: u32) -> CuResult {
    RECORDING.with_borrow_mut(|api| {
        api.calls
            .push(Call::Wait(stream as usize, event as usize, flags));
        if api.fail_wait {
            CUDA_ERROR_INVALID_VALUE
        } else {
            CUDA_SUCCESS
        }
    })
}

fn recording_driver(fail_timing: bool) -> SystemCudaDriver {
    RECORDING.with_borrow_mut(|api| {
        *api = RecordingApi {
            fail_timing,
            ..RecordingApi::default()
        };
    });
    let api = Api {
        cu_init: unexpected!(u32),
        cu_driver_get_version: unexpected!(*mut i32),
        cu_device_get_count: unexpected!(*mut i32),
        cu_device_get: unexpected!(*mut CuDevice, i32),
        cu_device_get_uuid: unexpected!(*mut [u8; 16], CuDevice),
        cu_device_get_name: unexpected!(*mut c_char, i32, CuDevice),
        cu_device_total_mem: unexpected!(*mut usize, CuDevice),
        cu_device_get_attribute: unexpected!(*mut i32, i32, CuDevice),
        cu_primary_ctx_retain: unexpected!(*mut *mut c_void, CuDevice),
        cu_primary_ctx_release: release_device,
        cu_ctx_set_current: context_current,
        cu_ctx_synchronize: context_synchronize,
        cu_stream_create: unexpected!(*mut CuStream, u32),
        cu_stream_destroy: release_pointer,
        cu_stream_synchronize: unexpected!(CuStream),
        cu_module_load_data_ex: unexpected!(
            *mut *mut c_void,
            *const c_void,
            u32,
            *mut i32,
            *mut *mut c_void
        ),
        cu_module_unload: release_pointer,
        cu_module_get_function: unexpected!(*mut *mut c_void, *mut c_void, *const c_char),
        cu_launch_kernel: launch,
        cu_mem_alloc: allocate,
        cu_mem_free: release_device_memory,
        cu_mem_get_info: unexpected!(*mut usize, *mut usize),
        cu_memcpy_htod: unexpected!(CuDevicePtr, *const c_void, usize),
        cu_memcpy_dtoh: unexpected!(*mut c_void, CuDevicePtr, usize),
        cu_memcpy_htod_async: upload,
        cu_mem_host_alloc: host_alloc,
        cu_mem_free_host: host_free,
        cu_memcpy_dtoh_async: download,
        cu_device_can_access_peer: unexpected!(*mut i32, CuDevice, CuDevice),
        cu_ctx_enable_peer_access: unexpected!(*mut c_void, u32),
        cu_memcpy_peer_async: unexpected!(
            CuDevicePtr,
            *mut c_void,
            CuDevicePtr,
            *mut c_void,
            usize,
            *mut c_void
        ),
        cu_memcpy_dtod_async: unexpected!(CuDevicePtr, CuDevicePtr, usize, *mut c_void),
        cu_stream_wait_event: wait_event,
        cu_memset_d8_async: memset,
        cu_event_create: event_create,
        cu_event_record: event_record,
        cu_event_synchronize: event_synchronize,
        cu_event_elapsed_time: event_elapsed,
        cu_event_destroy: destroy_event,
        cu_func_get_param_info: None,
        cu_func_get_attribute: None,
        cu_get_error_name: None,
        cu_get_error_string: None,
    };
    let mut driver = SystemCudaDriver::new();
    driver.loaded = Some(Loaded {
        api,
        _library: None,
    });
    driver.bound = Some(Bound {
        ordinal: 0,
        device: 0,
        context: Opaque(std::ptr::without_provenance_mut(0x200)),
        retain_id: allocate_retain_id(),
        transfer_stream: Opaque(std::ptr::without_provenance_mut(TRANSFER)),
    });
    driver.modules.insert(
        MODULE,
        ModuleRecord {
            module: Opaque(std::ptr::without_provenance_mut(0x300)),
            functions: BTreeMap::from([(
                ENTRY.to_owned(),
                FunctionRecord {
                    function: Opaque(std::ptr::without_provenance_mut(0x400)),
                    signature: EntrySignature {
                        param_sizes: vec![8, 8],
                    },
                },
            )]),
        },
    );
    for (id, pointer) in [
        (INPUT, INPUT_PTR),
        (OUTPUT, OUTPUT_PTR),
        (INDEPENDENT, INDEPENDENT_PTR),
    ] {
        driver.buffers.insert(
            id,
            BufferRecord {
                pointer,
                len: 4,
                last_compute: None,
                last_upload: None,
            },
        );
    }
    driver.buffers.insert(
        BULK,
        BufferRecord {
            pointer: BULK_PTR,
            len: BULK_LEN as u64,
            last_compute: None,
            last_upload: None,
        },
    );
    driver.set_gpu_timing(true);
    driver
}

fn submit_kernel(driver: &mut SystemCudaDriver) -> CudaResult<()> {
    let args = [INPUT, OUTPUT].map(|handle| {
        DriverArg::Buffer(BufferBinding {
            handle,
            offset: 0,
            span: 4,
        })
    });
    driver.launch(MODULE, ENTRY, &args, [1; 3], [1; 3])
}

#[test]
fn function_attributes_defaults_to_unsupported_without_a_driver_query() {
    // `RecordingRuntime` does not override the trait method, so a driver
    // without the query reports not-yet instead of fabricating zeros.
    let mut runtime = RecordingRuntime(SystemCudaDriver::new());
    let error = runtime
        .function_attributes(STREAM_MODULE, "kernel")
        .unwrap_err();
    assert_eq!(error.class, CudaErrorClass::UnsupportedNotYet);
}

#[test]
fn transfer_dependencies_precede_kernel_reads_and_downloads() {
    // Exercise both the reused timing-completion event and its non-timing
    // fallback: ordering must not depend on GPU timestamp availability.
    for fail_timing in [false, true] {
        let mut driver = recording_driver(fail_timing);
        driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
        driver.write_async(INDEPENDENT, 0, &[5, 6, 7, 8]).unwrap();
        submit_kernel(&mut driver).unwrap();
        driver.read_async(OUTPUT, 0, 4).unwrap();

        // This is the trace captured at the actual FFI submission boundary,
        // not labels appended by the test after invoking dependency helpers.
        // CUDA stream FIFO + record/wait semantics establish upload -> kernel
        // -> download. The unrelated upload must not add a compute wait.
        let mut expected = vec![
            Call::Upload(INPUT_PTR, vec![1, 2, 3, 4], TRANSFER),
            Call::Record(1, TRANSFER),
            Call::Upload(INDEPENDENT_PTR, vec![5, 6, 7, 8], TRANSFER),
            Call::Record(2, TRANSFER),
            Call::Wait(0, 1, 0),
        ];
        if !fail_timing {
            expected.push(Call::Record(3, 0));
        }
        expected.push(Call::Launch(vec![INPUT_PTR, OUTPUT_PTR], 0));
        let producer = if fail_timing { 3 } else { 4 };
        expected.extend([
            Call::Record(producer, 0),
            Call::Wait(TRANSFER, producer, 0),
            Call::Download(OUTPUT_PTR, 4, TRANSFER),
            Call::Record(producer + 1, TRANSFER),
        ]);
        assert_eq!(trace(), expected, "timing unavailable: {fail_timing}");
    }
}

#[test]
fn distinct_buffer_uploads_wait_in_argument_order() {
    let mut driver = recording_driver(false);
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
    driver.write_async(OUTPUT, 0, &[5, 6, 7, 8]).unwrap();
    let args = [OUTPUT, INPUT].map(|handle| {
        DriverArg::Buffer(BufferBinding {
            handle,
            offset: 0,
            span: 4,
        })
    });
    driver.launch(MODULE, ENTRY, &args, [1; 3], [1; 3]).unwrap();
    let calls = trace();
    let waits: Vec<_> = calls
        .iter()
        .filter(|call| matches!(call, Call::Wait(0, _, 0)))
        .cloned()
        .collect();
    assert_eq!(waits, [Call::Wait(0, 2, 0), Call::Wait(0, 1, 0)]);
    assert!(calls.contains(&Call::Launch(vec![OUTPUT_PTR, INPUT_PTR], 0)));
}

#[test]
fn duplicate_buffer_bindings_wait_once_and_reuse_upload_scratch() {
    let mut driver = recording_driver(false);
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: INPUT,
        offset: 0,
        span: 4,
    });
    driver
        .launch(MODULE, ENTRY, &[binding, binding], [1; 3], [1; 3])
        .unwrap();
    let calls = trace();
    assert_eq!(
        calls
            .iter()
            .filter(|call| matches!(call, Call::Wait(0, 1, 0)))
            .count(),
        1
    );
    assert!(calls.contains(&Call::Launch(vec![INPUT_PTR, INPUT_PTR], 0)));
    assert_eq!(driver.launch_buffer_ids, [INPUT]);
    let scratch = driver.launch_upload_events.as_ptr();
    driver.write_async(INPUT, 0, &[4, 3, 2, 1]).unwrap();
    driver
        .launch(MODULE, ENTRY, &[binding, binding], [1; 3], [1; 3])
        .unwrap();
    assert_eq!(driver.launch_upload_events.as_ptr(), scratch);
    assert_eq!(
        trace()
            .iter()
            .filter(|call| matches!(call, Call::Wait(0, _, 0)))
            .count(),
        2
    );
}

#[test]
fn second_launch_after_consumed_upload_does_not_wait_again() {
    // A launch that waited on an upload consumes it: the buffer's pending-
    // upload marker is cleared, so the next launch reading the same buffer
    // must not wait on the already-consumed upload event a second time.
    // Exercise both the timing-event and fallback completion paths.
    for fail_timing in [false, true] {
        let mut driver = recording_driver(fail_timing);
        driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
        submit_kernel(&mut driver).unwrap();
        submit_kernel(&mut driver).unwrap();

        // Only the first launch waits on the upload event (event 1); the
        // second launch's segment carries no wait at all.
        let mut expected = vec![
            Call::Upload(INPUT_PTR, vec![1, 2, 3, 4], TRANSFER),
            Call::Record(1, TRANSFER),
            Call::Wait(0, 1, 0),
        ];
        if !fail_timing {
            expected.push(Call::Record(2, 0));
        }
        let first_done = if fail_timing { 2 } else { 3 };
        expected.extend([
            Call::Launch(vec![INPUT_PTR, OUTPUT_PTR], 0),
            Call::Record(first_done, 0),
        ]);
        if !fail_timing {
            expected.push(Call::Record(4, 0));
        }
        let second_done = if fail_timing { 3 } else { 5 };
        expected.extend([
            Call::Launch(vec![INPUT_PTR, OUTPUT_PTR], 0),
            Call::Record(second_done, 0),
        ]);
        assert_eq!(trace(), expected, "timing unavailable: {fail_timing}");
    }
}

#[test]
fn failed_upload_wait_prevents_kernel_submission() {
    let mut driver = recording_driver(false);
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
    submit_kernel(&mut driver).unwrap();
    assert_eq!(driver.counters.launches, 1);

    // A failed launch puts the per-launch scratch back: the fields keep the
    // successful launch's refill, so the next launch reuses their storage
    // instead of growing fresh allocations.
    let device_pointers = driver.launch_device_pointers.as_ptr();
    let params = driver.launch_params.as_ptr();
    let buffer_ids = driver.launch_buffer_ids.as_ptr();
    driver.write_async(INPUT, 0, &[2, 2, 2, 2]).unwrap();
    RECORDING.with_borrow_mut(|api| api.fail_wait = true);
    let error = submit_kernel(&mut driver).unwrap_err();
    assert_eq!(error.result, Some(CUDA_ERROR_INVALID_VALUE));
    assert_eq!(
        trace(),
        [
            Call::Upload(INPUT_PTR, vec![1, 2, 3, 4], TRANSFER),
            Call::Record(1, TRANSFER),
            Call::Wait(0, 1, 0),
            Call::Record(2, 0),
            Call::Launch(vec![INPUT_PTR, OUTPUT_PTR], 0),
            Call::Record(3, 0),
            Call::Wait(TRANSFER, 3, 0),
            Call::Upload(INPUT_PTR, vec![2, 2, 2, 2], TRANSFER),
            Call::Record(4, TRANSFER),
            Call::Wait(0, 4, 0),
        ]
    );
    assert_eq!(driver.launch_device_pointers.as_ptr(), device_pointers);
    assert_eq!(driver.launch_params.as_ptr(), params);
    assert_eq!(driver.launch_buffer_ids.as_ptr(), buffer_ids);
    assert_eq!(driver.launch_device_pointers, [INPUT_PTR, OUTPUT_PTR]);

    RECORDING.with_borrow_mut(|api| api.fail_wait = false);
    submit_kernel(&mut driver).unwrap();
    assert_eq!(driver.counters.launches, 2);
    assert_eq!(driver.launch_device_pointers.as_ptr(), device_pointers);
}

#[test]
fn misaligned_device_pointer_refusal_keeps_launch_scratch() {
    let mut driver = recording_driver(false);
    submit_kernel(&mut driver).unwrap();
    assert_eq!(driver.counters.launches, 1);

    // The misaligned-pointer refusal returns before the parameter and buffer-id
    // scratch is taken. The device-pointer scratch must still be put back so
    // the next launch reuses it, and the refusal must not submit a kernel.
    let device_pointers = driver.launch_device_pointers.as_ptr();
    let params = driver.launch_params.as_ptr();
    let buffer_ids = driver.launch_buffer_ids.as_ptr();
    let trace_before = trace();

    driver.buffers.get_mut(&INPUT).unwrap().pointer = INPUT_PTR + 1;
    let error = submit_kernel(&mut driver).unwrap_err();
    assert_eq!(error.class, CudaErrorClass::Rejected);
    assert_eq!(driver.counters.launches, 1);
    assert_eq!(trace(), trace_before);
    assert_eq!(driver.launch_device_pointers.as_ptr(), device_pointers);
    assert_eq!(driver.launch_params.as_ptr(), params);
    assert_eq!(driver.launch_buffer_ids.as_ptr(), buffer_ids);
    // The refused launch refilled the scratch before it was rejected, so the
    // restored storage holds that launch's pointers; the next launch clears it.
    assert_eq!(driver.launch_device_pointers, [INPUT_PTR + 1, OUTPUT_PTR]);

    driver.buffers.get_mut(&INPUT).unwrap().pointer = INPUT_PTR;
    submit_kernel(&mut driver).unwrap();
    assert_eq!(driver.counters.launches, 2);
    assert_eq!(driver.launch_device_pointers.as_ptr(), device_pointers);
    assert_eq!(driver.launch_device_pointers, [INPUT_PTR, OUTPUT_PTR]);
}

#[test]
fn failed_producer_wait_prevents_download_submission() {
    let mut driver = recording_driver(false);
    submit_kernel(&mut driver).unwrap();
    RECORDING.with_borrow_mut(|api| api.fail_wait = true);
    let error = driver.read_async(OUTPUT, 0, 4).unwrap_err();
    assert_eq!(error.result, Some(CUDA_ERROR_INVALID_VALUE));
    assert_eq!(
        trace(),
        [
            Call::Record(1, 0),
            Call::Launch(vec![INPUT_PTR, OUTPUT_PTR], 0),
            Call::Record(2, 0),
            Call::Wait(TRANSFER, 2, 0),
        ]
    );
    assert!(driver.readbacks.is_empty());
}

#[test]
fn upload_into_a_fresh_buffer_waits_for_its_zero_fill() {
    // `alloc` zero-fills on the default stream, behind every queued launch;
    // the transfer stream does not wait on that stream by itself. An upload
    // issued right after the allocation must wait for the fill, or the fill
    // runs after the copy and erases it (a scalar argument slot read as zero).
    let mut driver = recording_driver(false);
    let fresh = driver.alloc(64).unwrap();
    driver.write_async(fresh, 0, &[9, 0, 0, 0]).unwrap();
    assert_eq!(
        trace(),
        [
            Call::Memset(ALLOCATED_PTR, 64, 0),
            Call::Record(1, 0),
            Call::Wait(TRANSFER, 1, 0),
            Call::Upload(ALLOCATED_PTR, vec![9, 0, 0, 0], TRANSFER),
            Call::Record(2, TRANSFER),
        ]
    );
}

#[test]
fn blocking_read_makes_one_context_sync_and_no_stream_sync() {
    // The context sync covers the transfer stream too, so a read issues one
    // blocking wait and never a `cuStreamSynchronize`. The fixture's stream
    // synchronize records `Unexpected` and fails, so an accidental stream wait
    // fails this test as well as the exact trace below. Retired events return
    // to the ordering pool and are destroyed when the driver drops.
    let (mut runtime, _module) = stream_runtime();
    let buffer = runtime.alloc(4).expect("a read slab");
    clear_trace();
    let bytes = runtime.read(buffer, 0, 4).expect("blocking read");
    assert_eq!(bytes, vec![0; 4]);
    assert_eq!(
        trace(),
        [
            Call::Wait(TRANSFER, 1, 0),
            Call::Download(ALLOCATED_PTR, 4, TRANSFER),
            Call::ContextSync,
        ]
    );
    clear_trace();
    drop(runtime);
    assert!(
        trace().contains(&Call::Destroy(1)),
        "driver drop must destroy pooled ordering events"
    );
}

#[test]
fn completed_readbacks_reclaim_transfer_staging_and_events() {
    // 4096 upload/readback rounds over a 1 MiB buffer. Each completed readback
    // retires the transfer-stream events it proved complete and frees the
    // staging blocks whose operations have finished; without that, pinned
    // memory and CUDA events grow by one per round.
    const ROUNDS: usize = 4096;
    let mut driver = recording_driver(false);
    let payload = vec![0xA5_u8; BULK_LEN];
    // Pinned staging for the upload plus the readback's own destination.
    let pinned_limit = 2 * BULK_LEN + BULK_LEN;

    for round in 0..ROUNDS {
        // Keep the recorded trace bounded; each round's trace is inspected
        // through the counters and the pinned-memory total below.
        clear_trace();
        driver.write_async(BULK, 0, &payload).unwrap();
        let transfer = driver.read_async(BULK, 0, BULK_LEN as u64).unwrap();
        assert!(
            driver.batch.transfer_event_count() <= 2,
            "round {round}: {} transfer events pending",
            driver.batch.transfer_event_count()
        );
        assert!(
            live_pinned_bytes() <= pinned_limit,
            "round {round}: {} pinned bytes live",
            live_pinned_bytes()
        );
        let bytes = driver.complete_readback(transfer).unwrap();
        assert_eq!(bytes.len(), BULK_LEN);
        assert!(
            driver.batch.transfer_event_count() <= 2,
            "round {round}: {} transfer events pending after completion",
            driver.batch.transfer_event_count()
        );
        assert!(
            live_pinned_bytes() <= pinned_limit,
            "round {round}: {} pinned bytes live after completion",
            live_pinned_bytes()
        );
    }
    assert_eq!(RECORDING.with_borrow(|api| api.host_allocations), 2);
    drop(driver);
    assert_eq!(live_pinned_bytes(), 0);
}

#[test]
fn readback_pool_keeps_live_destinations_separate_and_reuses_size_classes() {
    let mut driver = recording_driver(false);
    let first = driver.read_async(BULK, 0, 5).unwrap();
    let second = driver.read_async(BULK, 0, 7).unwrap();
    assert_eq!(RECORDING.with_borrow(|api| api.host_allocations), 2);
    assert_eq!(driver.complete_readback(first).unwrap().len(), 5);
    let third = driver.read_async(BULK, 0, 8).unwrap();
    assert_eq!(RECORDING.with_borrow(|api| api.host_allocations), 2);
    assert_eq!(driver.complete_readback(second).unwrap().len(), 7);
    assert_eq!(driver.complete_readback(third).unwrap().len(), 8);
    let empty = driver.read_async(BULK, 0, 0).unwrap();
    assert!(driver.complete_readback(empty).unwrap().is_empty());
    assert_eq!(RECORDING.with_borrow(|api| api.host_allocations), 2);
    drop(driver);
    assert_eq!(live_pinned_bytes(), 0);
}

#[test]
fn completed_readback_retires_markers_without_waiting_before_rerecord() {
    // A later readback proves an earlier upload on the transfer stream has
    // finished. Watermark liveness retires those markers in O(1) and returns
    // their events to `ordering_pool` without scanning buffers or readbacks:
    // no Wait may name a retired marker's event before that event is
    // re-recorded, and even after a pooled event is re-recorded for an
    // unrelated buffer, the stale marker on the original buffer stays dead.
    let mut driver = recording_driver(false);
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
    let transfer = driver.read_async(OUTPUT, 0, 4).unwrap();
    driver.complete_readback(transfer).unwrap();

    assert!(
        driver.buffers.get(&INPUT).is_some_and(|buffer| {
            driver.batch.live_event(buffer.last_upload).is_none()
                && driver.batch.live_event(buffer.last_compute).is_none()
        }),
        "the upload's buffer still exposes a live retired marker"
    );
    assert!(
        driver.buffers.get(&OUTPUT).is_some_and(|buffer| {
            driver.batch.live_event(buffer.last_upload).is_none()
                && driver.batch.live_event(buffer.last_compute).is_none()
        }),
        "the readback's buffer still exposes a live retired marker"
    );
    assert!(driver.readbacks.is_empty());

    let retired: BTreeSet<usize> = driver
        .ordering_pool
        .iter()
        .map(|event| event.0 as usize)
        .collect();
    assert_eq!(
        retired,
        BTreeSet::from([1, 2]),
        "the completed readback should return both transfer events to ordering_pool"
    );
    assert!(
        !trace().iter().any(|call| matches!(call, Call::Destroy(_))),
        "retired events should be pooled rather than destroyed mid-session"
    );

    // A later launch touching INPUT and OUTPUT must not wait on any event
    // retired above before it is re-recorded.
    clear_trace();
    submit_kernel(&mut driver).unwrap();
    let calls = trace();
    let mut rerecorded = BTreeSet::new();
    for call in &calls {
        match *call {
            Call::Record(event, _) => {
                rerecorded.insert(event);
            }
            Call::Wait(_, waited, _) => {
                assert!(
                    !retired.contains(&waited) || rerecorded.contains(&waited),
                    "Wait issued on retired event {waited} before it was re-recorded: {calls:?}"
                );
            }
            _ => {}
        }
    }
    assert!(
        !calls.contains(&Call::Wait(0, 1, 0)) && !calls.contains(&Call::Wait(0, 2, 0)),
        "the launch waited on a retired transfer marker: {calls:?}"
    );

    // Now test the pooled re-record aliasing case: retire INPUT's upload
    // marker, let an unrelated upload pop and re-record both pooled events,
    // and confirm a launch touching INPUT/OUTPUT still issues no Wait.
    driver.sync().unwrap();
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
    let transfer = driver.read_async(OUTPUT, 0, 4).unwrap();
    driver.complete_readback(transfer).unwrap();
    driver.write_async(INDEPENDENT, 0, &[5, 6, 7, 8]).unwrap();
    driver
        .write_async(INDEPENDENT, 0, &[9, 10, 11, 12])
        .unwrap();
    clear_trace();
    submit_kernel(&mut driver).unwrap();
    let calls = trace();
    assert!(
        !calls.iter().any(|call| matches!(call, Call::Wait(..))),
        "stale marker on INPUT/OUTPUT spuriously waited on a re-recorded pooled event: {calls:?}"
    );

    let total_created = RECORDING.with_borrow(|api| api.next_event);
    clear_trace();
    drop(driver);
    let destroyed: BTreeSet<usize> = trace()
        .into_iter()
        .filter_map(|call| match call {
            Call::Destroy(event) => Some(event),
            _ => None,
        })
        .collect();
    assert_eq!(
        destroyed.len(),
        total_created,
        "driver drop must destroy every created event exactly once"
    );
}

#[test]
fn steady_state_launch_and_sync_rounds_bound_event_creation() {
    // Steady-state K launch+sync rounds must reuse pooled events so total
    // `cuEventCreate` calls stay bounded independent of K, with separate pools
    // for timing (`flags = 0`) and ordering (`CU_EVENT_DISABLE_TIMING`) events.
    const ROUNDS: usize = 64;

    // 1. Timed launches: 2 launches per round need 4 timing events total across
    //    all K rounds.
    {
        let mut driver = recording_driver(false);
        driver.set_gpu_timing(true);
        for _ in 0..ROUNDS {
            clear_trace();
            submit_kernel(&mut driver).unwrap();
            submit_kernel(&mut driver).unwrap();
            driver.sync().unwrap();
            assert!(
                !trace().iter().any(|call| matches!(call, Call::Destroy(_))),
                "steady-state launch+sync should pool events instead of destroying them"
            );
        }
        RECORDING.with_borrow(|api| {
            assert_eq!(
                api.event_flags.len(),
                4,
                "expected 4 timing events across {ROUNDS} rounds, got {}",
                api.event_flags.len()
            );
            assert!(api.event_flags.iter().all(|flags| *flags == 0));
        });
        assert_eq!(driver.timing_pool.len(), 4);
        assert!(driver.ordering_pool.is_empty());
        clear_trace();
        drop(driver);
        let destroyed_count = trace()
            .iter()
            .filter(|call| matches!(call, Call::Destroy(_)))
            .count();
        assert_eq!(destroyed_count, 4);
    }

    // 2. Untimed upload + launch + readback + complete_readback + sync rounds:
    //    bounded ordering event creation independent of K, and toggling timing
    //    back on never pulls `CU_EVENT_DISABLE_TIMING` events from ordering_pool.
    {
        let mut driver = recording_driver(false);
        driver.set_gpu_timing(false);
        for _ in 0..ROUNDS {
            clear_trace();
            driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
            submit_kernel(&mut driver).unwrap();
            let transfer = driver.read_async(OUTPUT, 0, 4).unwrap();
            assert_eq!(driver.complete_readback(transfer).unwrap().len(), 4);
            driver.sync().unwrap();
            assert!(
                !trace().iter().any(|call| matches!(call, Call::Destroy(_))),
                "steady-state untimed rounds should pool ordering events"
            );
        }
        let untimed_created = RECORDING.with_borrow(|api| {
            assert!(
                api.event_flags
                    .iter()
                    .all(|flags| *flags == CU_EVENT_DISABLE_TIMING)
            );
            api.event_flags.len()
        });
        assert!(
            untimed_created <= 3,
            "expected at most 3 ordering events across {ROUNDS} rounds, got {untimed_created}"
        );
        assert_eq!(driver.ordering_pool.len(), untimed_created);
        assert!(driver.timing_pool.is_empty());

        // Switching to timed launches must allocate fresh timing-enabled events
        // instead of reusing ordering events with `CU_EVENT_DISABLE_TIMING`.
        driver.set_gpu_timing(true);
        submit_kernel(&mut driver).unwrap();
        driver.sync().unwrap();
        let total_created = RECORDING.with_borrow(|api| {
            assert_eq!(
                api.event_flags.iter().filter(|flags| **flags == 0).count(),
                2
            );
            api.event_flags.len()
        });
        assert_eq!(driver.timing_pool.len(), 2);
        assert_eq!(driver.ordering_pool.len(), untimed_created);

        clear_trace();
        drop(driver);
        let destroyed_count = trace()
            .iter()
            .filter(|call| matches!(call, Call::Destroy(_)))
            .count();
        assert_eq!(destroyed_count, total_created);
    }
}

#[test]
fn completed_readback_keeps_compute_stream_events() {
    // A progressing transfer stream proves only its own earlier operations.
    // With timing capture unavailable the launch records a fallback
    // compute-completion event, tagged Other so a later readback's partial
    // drain leaves it live for the ordering waits that still name it.
    let mut driver = recording_driver(true);
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
    submit_kernel(&mut driver).unwrap();
    // Upload (event 1), the launch's Other completion event (2), then an
    // unrelated readback on the transfer stream (3); its destination buffer
    // never waited on the launch, so only the transfer stream is involved.
    let compute = driver
        .batch
        .transfer_events()
        .into_iter()
        .find_map(|(event, stream, _)| (stream == StreamTag::Other).then_some(event))
        .expect("the launch recorded no compute completion event");
    let transfer = driver.read_async(INDEPENDENT, 0, 4).unwrap();
    clear_trace();
    driver.complete_readback(transfer).unwrap();

    assert!(
        driver.batch.needs_sync(),
        "the completed readback ended the batch"
    );
    assert!(
        driver
            .batch
            .transfer_events()
            .iter()
            .any(|(event, stream, _)| *event == compute && *stream == StreamTag::Other),
        "the partial drain removed the compute completion event"
    );
    let calls = trace();
    assert!(
        !calls.contains(&Call::Destroy(compute.0 as usize)),
        "the partial drain destroyed the compute completion event"
    );
    assert!(
        !driver.ordering_pool.contains(&compute),
        "the partial drain pooled the still-live compute completion event"
    );
    for id in [INPUT, OUTPUT] {
        assert!(
            driver
                .buffers
                .get(&id)
                .is_some_and(|buffer| driver.batch.live_event(buffer.last_compute) == Some(compute)),
            "buffer {} stopped naming the live compute completion event",
            id.0
        );
    }

    // The still-live compute event is still used for ordering: a readback of
    // a buffer the launch wrote waits on it before the copy is enqueued.
    clear_trace();
    driver.read_async(OUTPUT, 0, 4).unwrap();
    assert!(
        trace().contains(&Call::Wait(TRANSFER, compute.0 as usize, 0)),
        "the readback did not wait on the live compute completion event"
    );
}

// A chunked `Lanes` stream reaches the same recorded FFI boundary through the
// runtime's own submission path: the recording driver supplies discovery,
// partition binding and module loading, and `CudaRuntime::new` wraps it, so
// uploads, launches, downloads, events and waits are production calls.

const STREAM_ENTRY: &str = "stream_lanes";
const STREAM_MODULE: HandleId = HandleId(10);
const STREAM_LANES: u64 = 48;
const STREAM_ELEMENT_BYTES: u64 = 4;
const STREAM_BLOCK: u32 = 8;
const STREAM_RING: usize = 3;
const STREAM_CHUNKS: usize = 6;
const STREAM_BUDGET: u64 = 1 << 20;
const STREAM_UUID: &str = "5b1ec7ca-2222-4333-8444-555566667777";
const RECORDING_CLASS: DeviceClass = DeviceClass::Backend(DeviceBackend::Cuda);

fn stream_device() -> CudaDeviceInfo {
    CudaDeviceInfo {
        ordinal: 0,
        name: "Recording CUDA".into(),
        uuid: STREAM_UUID.into(),
        total_bytes: 1 << 30,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }
}

/// The recording driver behind a [`CudaRuntime`]. Discovery, the partition
/// binding and module loading are seeded; every transfer, launch, event and
/// wait is the system driver's production path.
struct RecordingRuntime(SystemCudaDriver);

impl CudaDriver for RecordingRuntime {
    fn bound_ordinal(&self) -> Option<u32> {
        CudaDriver::bound_ordinal(&self.0)
    }

    fn discover(&mut self) -> CudaResult<Vec<CudaDeviceInfo>> {
        Ok(vec![stream_device()])
    }

    fn bind(&mut self, _ordinal: u32) -> CudaResult<()> {
        // `recording_driver` already seeds the bound primary context.
        Ok(())
    }

    fn load_module(&mut self, _image: &[u8], entries: &[String]) -> CudaResult<LoadedModule> {
        let functions: BTreeMap<String, FunctionRecord> = entries
            .iter()
            .map(|entry| {
                (
                    entry.clone(),
                    FunctionRecord {
                        function: Opaque(std::ptr::without_provenance_mut(0x500)),
                        // Two buffer pointers and two eight-byte inline words.
                        signature: EntrySignature {
                            param_sizes: vec![8, 8, 8, 16],
                        },
                    },
                )
            })
            .collect();
        let signatures = functions
            .iter()
            .map(|(name, record)| (name.clone(), record.signature.clone()))
            .collect();
        self.0.modules.insert(
            STREAM_MODULE,
            ModuleRecord {
                module: Opaque(std::ptr::without_provenance_mut(0x300)),
                functions,
            },
        );
        Ok(LoadedModule {
            id: STREAM_MODULE,
            entries: signatures,
        })
    }

    fn alloc(&mut self, bytes: u64) -> CudaResult<HandleId> {
        CudaDriver::alloc(&mut self.0, bytes)
    }

    fn memory_info(&mut self) -> CudaResult<(u64, u64)> {
        CudaDriver::memory_info(&mut self.0)
    }

    fn write(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()> {
        CudaDriver::write(&mut self.0, id, offset, bytes)
    }

    fn write_async(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()> {
        CudaDriver::write_async(&mut self.0, id, offset, bytes)
    }

    fn read_async(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<CudaTransferId> {
        CudaDriver::read_async(&mut self.0, id, offset, len)
    }

    fn complete_readback(&mut self, transfer: CudaTransferId) -> CudaResult<Vec<u8>> {
        CudaDriver::complete_readback(&mut self.0, transfer)
    }

    fn launch(
        &mut self,
        module: HandleId,
        entry: &str,
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> CudaResult<()> {
        CudaDriver::launch(&mut self.0, module, entry, args, grid, block)
    }

    fn record_event(&mut self) -> CudaResult<StreamEvent> {
        CudaDriver::record_event(&mut self.0)
    }

    fn wait_event(&mut self, event: StreamEvent) -> CudaResult<()> {
        CudaDriver::wait_event(&mut self.0, event)
    }

    fn release_event(&mut self, event: StreamEvent) {
        CudaDriver::release_event(&mut self.0, event);
    }

    fn read(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<Vec<u8>> {
        CudaDriver::read(&mut self.0, id, offset, len)
    }

    fn sync(&mut self) -> CudaResult<()> {
        CudaDriver::sync(&mut self.0)
    }

    fn release(&mut self, id: HandleId) -> CudaResult<()> {
        CudaDriver::release(&mut self.0, id)
    }

    fn clear(&mut self, id: HandleId) -> CudaResult<()> {
        CudaDriver::clear(&mut self.0, id)
    }

    fn clear_range(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<()> {
        CudaDriver::clear_range(&mut self.0, id, offset, len)
    }

    fn counters(&self) -> DriverCounters {
        CudaDriver::counters(&self.0)
    }

    fn gpu_timer_available(&self) -> Option<bool> {
        CudaDriver::gpu_timer_available(&self.0)
    }
}

/// An opened recording runtime and its streamed `Lanes` module. Timing
/// events are unavailable, so a launch records exactly one ordering event and
/// its compute dependency is unambiguous in the trace.
fn stream_runtime() -> (CudaRuntime<RecordingRuntime>, ModuleId) {
    let mut runtime = CudaRuntime::new(RecordingRuntime(recording_driver(true)));
    let snapshot = runtime.discover().expect("recording discovery");
    let entry = snapshot
        .devices()
        .values()
        .next()
        .expect("one recording device");
    let partition = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        RECORDING_CLASS,
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(STREAM_BUDGET),
        SafePhysicalLimit::new(STREAM_BUDGET),
    )
    .expect("recording partition");
    runtime
        .open_partition(&partition)
        .expect("open recording partition");
    let module = runtime
        .compile(&ModuleSource::new(
            ".visible .entry stream_lanes() { ret; }",
            vec![STREAM_ENTRY.to_owned()],
        ))
        .expect("compile streamed entry");
    (runtime, module)
}

fn stream_op() -> PartitionOperation {
    PartitionOperation::Lanes {
        lanes: STREAM_LANES,
        bindings: vec![
            PartitionBinding {
                argument: 0,
                origin_argument: Some(InlineWord {
                    argument: 3,
                    offset_bytes: 0,
                }),
                element_bytes: STREAM_ELEMENT_BYTES,
                elements: STREAM_LANES,
                read_offsets: None,
                written: false,
            },
            PartitionBinding {
                argument: 1,
                origin_argument: None,
                element_bytes: STREAM_ELEMENT_BYTES,
                elements: STREAM_LANES,
                read_offsets: None,
                written: true,
            },
        ],
        fault_binding: None,
    }
}

/// The complete host input tensor: one `i32` per lane.
fn stream_input() -> Vec<u8> {
    (0..STREAM_LANES as i32)
        .flat_map(|lane| (lane * 3 - 7).to_le_bytes())
        .collect()
}

/// One recorded call index per streamed chunk, with the events the trace shows
/// it waiting on.
#[derive(Debug, Clone)]
struct ChunkCalls {
    upload: usize,
    upload_pointer: CuDevicePtr,
    upload_bytes: Vec<u8>,
    upload_event_at: usize,
    upload_event: usize,
    launch: usize,
    launch_pointers: Vec<CuDevicePtr>,
    compute_event: usize,
    download: usize,
}

/// The next recorded event on `stream` at or after `from`, with its index.
fn next_record(calls: &[Call], from: usize, stream: usize) -> (usize, usize) {
    calls[from..]
        .iter()
        .enumerate()
        .find_map(|(offset, call)| match call {
            Call::Record(event, at) if *at == stream => Some((from + offset, *event)),
            _ => None,
        })
        .expect("a recorded ordering event")
}

/// Read the trace as one entry per streamed chunk: uploads, launches and
/// downloads happen in chunk order.
fn streamed_chunks(calls: &[Call]) -> Vec<ChunkCalls> {
    let uploads: Vec<(usize, CuDevicePtr, Vec<u8>)> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| match call {
            Call::Upload(pointer, bytes, stream) if *stream == TRANSFER => {
                Some((index, *pointer, bytes.clone()))
            }
            _ => None,
        })
        .collect();
    let launches: Vec<(usize, Vec<CuDevicePtr>)> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| match call {
            Call::Launch(pointers, stream) if *stream == 0 => Some((index, pointers.clone())),
            _ => None,
        })
        .collect();
    let downloads: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| match call {
            Call::Download(_, _, stream) if *stream == TRANSFER => Some(index),
            _ => None,
        })
        .collect();
    assert_eq!(
        launches.len(),
        uploads.len(),
        "one launch per uploaded chunk"
    );
    assert_eq!(
        downloads.len(),
        uploads.len(),
        "one download per uploaded chunk"
    );
    uploads
        .into_iter()
        .zip(launches)
        .zip(downloads)
        .map(
            |(((upload, upload_pointer, upload_bytes), (launch, launch_pointers)), download)| {
                let (upload_event_at, upload_event) = next_record(calls, upload, TRANSFER);
                let (_, compute_event) = next_record(calls, launch, 0);
                ChunkCalls {
                    upload,
                    upload_pointer,
                    upload_bytes,
                    upload_event_at,
                    upload_event,
                    launch,
                    launch_pointers,
                    compute_event,
                    download,
                }
            },
        )
        .collect()
}

/// The last event `stream` waited on within `calls[start..stop]`.
fn last_wait(calls: &[Call], start: usize, stop: usize) -> Option<(usize, usize, u32)> {
    calls[start..stop]
        .iter()
        .filter_map(|call| match call {
            Call::Wait(stream, event, flags) => Some((*stream, *event, *flags)),
            _ => None,
        })
        .last()
}

/// The last event `stream` waited on within `calls[start..stop]`.
fn last_stream_wait(
    calls: &[Call],
    stream: usize,
    start: usize,
    stop: usize,
) -> Option<(usize, usize, u32)> {
    calls[start..stop]
        .iter()
        .filter_map(|call| match call {
            Call::Wait(at, event, flags) if *at == stream => Some((*at, *event, *flags)),
            _ => None,
        })
        .last()
}

/// The tensor, the launch arguments and the op one streamed call needs.
fn stream_fixture(
    runtime: &mut CudaRuntime<RecordingRuntime>,
    input: &[u8],
    ring: &mut Ring<StreamEvent, Option<ReadbackToken>>,
) -> (
    Vec<Arg<'static>>,
    PartitionOperation,
    StreamHostInputs<'static>,
) {
    let extent = STREAM_LANES * STREAM_ELEMENT_BYTES;
    let input_handle = runtime.alloc(extent).expect("input slab");
    let output_handle = runtime.alloc(extent).expect("output slab");
    let range: &'static [u8] = Box::leak(vec![0_u8; 8].into_boxed_slice());
    let origin: &'static [u8] = Box::leak(vec![0_u8; 16].into_boxed_slice());
    let args = vec![
        Arg::Buffer {
            id: input_handle.id,
            offset_bytes: 0,
            span_bytes: extent,
        },
        Arg::Buffer {
            id: output_handle.id,
            offset_bytes: 0,
            span_bytes: extent,
        },
        Arg::Bytes(range),
        Arg::Bytes(origin),
    ];
    let host: &'static [u8] = Box::leak(input.to_vec().into_boxed_slice());
    let buffers: &'static [(usize, &'static [u8])] =
        Box::leak(vec![(0_usize, host)].into_boxed_slice());
    *ring = Ring::new(STREAM_RING, 1);
    (args, stream_op(), StreamHostInputs { buffers })
}

#[test]
fn streamed_lanes_orders_each_chunk_against_its_own_slot_events() {
    let input = stream_input();
    let (mut runtime, module) = stream_runtime();
    let mut ring = Ring::new(STREAM_RING, 1);
    let (args, op, host_inputs) = stream_fixture(&mut runtime, &input, &mut ring);
    clear_trace();
    let outcome = stream_lanes(
        &mut runtime,
        module,
        STREAM_ENTRY,
        &args,
        LaunchGeometry::new([1, 1, 1], [STREAM_BLOCK, 1, 1]),
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        &op,
        u64::from(STREAM_BLOCK) * STREAM_ELEMENT_BYTES,
        host_inputs,
        &mut ring,
    )
    .expect("streamed lanes over the recording driver");
    assert_eq!(outcome.chunks as usize, STREAM_CHUNKS);
    assert_eq!(outcome.calls as usize, STREAM_CHUNKS);
    assert_eq!(outcome.launches.len(), STREAM_CHUNKS);
    assert_eq!(
        outcome.chunk_bytes,
        u64::from(STREAM_BLOCK) * STREAM_ELEMENT_BYTES
    );

    let calls = trace();
    let chunks = streamed_chunks(&calls);
    assert_eq!(chunks.len(), STREAM_CHUNKS);
    let chunk_bytes = usize::try_from(outcome.chunk_bytes).expect("chunk bytes");

    for (index, chunk) in chunks.iter().enumerate() {
        assert_eq!(
            chunk.upload_bytes,
            input[index * chunk_bytes..(index + 1) * chunk_bytes],
            "chunk {index} uploaded its own lane window"
        );
        assert_eq!(
            chunk.launch_pointers.first(),
            Some(&chunk.upload_pointer),
            "chunk {index} launched a buffer other than its slot's upload"
        );
        // The launch waits on the upload of its own chunk's slot: the last
        // wait the launch stream carries before the kernel names it.
        assert_eq!(
            last_wait(&calls, chunk.upload_event_at + 1, chunk.launch),
            Some((0, chunk.upload_event, 0)),
            "chunk {index}'s launch did not wait on its own upload event"
        );
        // The download's transfer stream waits on this chunk's compute event.
        assert_eq!(
            last_wait(&calls, chunk.launch + 1, chunk.download),
            Some((TRANSFER, chunk.compute_event, 0)),
            "chunk {index}'s download did not wait on its own compute event"
        );
    }

    // Ring slots are the same allocations, reused in order: chunk `index`
    // takes the slot chunk `index - ring` released, and its upload is ordered
    // after that chunk's compute.
    let distinct: BTreeSet<CuDevicePtr> = chunks[..STREAM_RING]
        .iter()
        .map(|chunk| chunk.upload_pointer)
        .collect();
    assert_eq!(distinct.len(), STREAM_RING, "the ring's slots are distinct");
    for index in STREAM_RING..chunks.len() {
        let previous = index - STREAM_RING;
        assert_eq!(
            chunks[index].upload_pointer, chunks[previous].upload_pointer,
            "chunk {index} did not reuse chunk {previous}'s slot"
        );
        assert_eq!(
            chunks[index].launch_pointers.get(1),
            chunks[previous].launch_pointers.get(1),
            "chunk {index} did not reuse chunk {previous}'s output allocation"
        );
        // The upload runs on the transfer stream, so only a transfer-stream
        // wait orders it: `write_async` makes the transfer stream wait on the
        // slot buffer's last compute, the previous launch's completion event.
        assert_eq!(
            last_stream_wait(
                &calls,
                TRANSFER,
                chunks[previous].download,
                chunks[index].upload
            ),
            Some((TRANSFER, chunks[previous].compute_event, 0)),
            "chunk {index}'s reuse upload was not ordered after chunk {previous}'s compute on \
             the transfer stream"
        );
    }
}

#[test]
fn a_failed_upload_prevents_the_dependent_launch() {
    let input = stream_input();
    let (mut runtime, module) = stream_runtime();
    let mut ring = Ring::new(STREAM_RING, 1);
    let (args, op, host_inputs) = stream_fixture(&mut runtime, &input, &mut ring);
    // The second upload belongs to chunk 1; chunk 0 already launched.
    RECORDING.with_borrow_mut(|api| api.fail_upload_at = Some(2));
    clear_trace();
    let error = stream_lanes(
        &mut runtime,
        module,
        STREAM_ENTRY,
        &args,
        LaunchGeometry::new([1, 1, 1], [STREAM_BLOCK, 1, 1]),
        InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        &op,
        u64::from(STREAM_BLOCK) * STREAM_ELEMENT_BYTES,
        host_inputs,
        &mut ring,
    )
    .expect_err("the injected upload failure is reported");
    assert_eq!(error.code, E_INVALID_ARGS);
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "chunk" && value == "1"),
        "the failure is attributed to chunk 1: {:?}",
        error.args
    );
    assert!(
        !error.args.iter().any(|(name, _)| *name == "cleanup_error"),
        "every ring allocation was released: {:?}",
        error.args
    );

    let calls = trace();
    let uploads: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| match call {
            Call::Upload(_, _, stream) if *stream == TRANSFER => Some(index),
            _ => None,
        })
        .collect();
    assert_eq!(uploads.len(), 2, "chunk 1's upload is the one that failed");
    let failed = uploads[1];
    assert_eq!(
        calls
            .iter()
            .filter(|call| matches!(call, Call::Launch(..)))
            .count(),
        1,
        "only chunk 0 launched"
    );
    assert!(
        !calls[failed..]
            .iter()
            .any(|call| matches!(call, Call::Launch(..))),
        "a launch was submitted after the failed upload: {calls:?}"
    );
}

#[test]
fn timing_gate_skips_timestamps_and_handles_toggle() {
    let mut driver = recording_driver(false);
    driver.set_gpu_timing(false);
    for _ in 0..3 {
        submit_kernel(&mut driver).unwrap();
    }
    driver.sync().unwrap();
    RECORDING.with_borrow(|api| {
        assert!(
            api.event_flags
                .iter()
                .all(|flags| *flags == CU_EVENT_DISABLE_TIMING)
        );
        assert_eq!(api.elapsed_calls, 0);
    });
    assert_eq!(driver.gpu_timer_available(), None);
    assert!(driver.last_step_gpu_timing().is_none());
    driver.set_gpu_timing(true);
    submit_kernel(&mut driver).unwrap();
    driver.sync().unwrap();
    RECORDING.with_borrow(|api| {
        assert_eq!(
            api.event_flags.iter().filter(|flags| **flags == 0).count(),
            2
        );
        assert!(api.elapsed_calls > 0);
    });
    assert!(driver.last_step_gpu_timing().is_some());
    driver.set_gpu_timing(false);
    submit_kernel(&mut driver).unwrap();
    driver.sync().unwrap();
    assert!(driver.last_step_gpu_timing().is_none());
}

#[test]
fn repeated_launches_reuse_argument_storage_and_dedupe_buffers() {
    let mut driver = recording_driver(false);
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();
    let duplicate = [INPUT, INPUT].map(|handle| {
        DriverArg::Buffer(BufferBinding {
            handle,
            offset: 0,
            span: 4,
        })
    });
    clear_trace();
    driver
        .launch(MODULE, ENTRY, &duplicate, [1; 3], [1; 3])
        .unwrap();

    // Both arguments carry the same handle: one dependency marker and one wait
    // on the pending upload, but the kernel still receives two device pointers.
    assert_eq!(driver.launch_buffer_ids, [INPUT]);
    assert_eq!(driver.launch_device_pointers, [INPUT_PTR, INPUT_PTR]);
    assert_eq!(
        trace()
            .iter()
            .filter(|call| matches!(call, Call::Wait(0, 1, 0)))
            .count(),
        1
    );

    // The next launches refill the same allocations instead of growing new ones.
    let device_pointers = driver.launch_device_pointers.as_ptr();
    let params = driver.launch_params.as_ptr();
    let buffer_ids = driver.launch_buffer_ids.as_ptr();
    for _ in 0..4 {
        submit_kernel(&mut driver).unwrap();
    }
    assert_eq!(driver.launch_device_pointers.as_ptr(), device_pointers);
    assert_eq!(driver.launch_params.as_ptr(), params);
    assert_eq!(driver.launch_buffer_ids.as_ptr(), buffer_ids);
    assert_eq!(driver.launch_device_pointers, [INPUT_PTR, OUTPUT_PTR]);
    assert_eq!(driver.launch_buffer_ids, [INPUT, OUTPUT]);
}

#[test]
fn stream_idle_retains_boundary_until_cross_batch_query() {
    let mut driver = recording_driver(false);
    driver.begin_stream_idle();
    submit_kernel(&mut driver).unwrap();
    driver.sync().unwrap();
    let first = trace();
    let first_end = first
        .iter()
        .filter_map(|call| match call {
            Call::Record(event, 0) => Some(*event),
            _ => None,
        })
        .nth(1)
        .unwrap();
    assert!(!first.contains(&Call::Destroy(first_end)));
    assert!(
        !driver
            .timing_pool
            .iter()
            .any(|event| event.0 as usize == first_end),
        "retained boundary event must not enter timing_pool before cross-batch query"
    );
    clear_trace();
    submit_kernel(&mut driver).unwrap();
    let second_records: Vec<usize> = trace()
        .iter()
        .filter_map(|call| match call {
            Call::Record(event, 0) => Some(*event),
            _ => None,
        })
        .collect();
    let second_start = second_records[0];
    let second_end = second_records[1];
    assert_ne!(
        second_start, first_end,
        "retained boundary event must not be reused as batch 2 start"
    );
    assert_ne!(
        second_end, first_end,
        "retained boundary event must not be reused as batch 2 end"
    );
    driver.sync().unwrap();
    assert_eq!(driver.last_stream_gap_ns(), Some(1_000));
    assert!(RECORDING.with_borrow(|api| api.elapsed_pairs.contains(&(first_end, second_start))));
    assert_eq!(
        driver
            .timing_pool
            .iter()
            .filter(|event| event.0 as usize == first_end)
            .count(),
        1,
        "first_end should return to timing_pool once after the cross-batch query"
    );
    assert!(
        !driver
            .timing_pool
            .iter()
            .any(|event| event.0 as usize == second_end),
        "second_end must remain retained in stream_idle until end_stream_idle"
    );
    driver.end_stream_idle();
    assert_eq!(
        driver
            .timing_pool
            .iter()
            .filter(|event| event.0 as usize == second_end)
            .count(),
        1,
        "end_stream_idle should return second_end to timing_pool once"
    );
    clear_trace();
    drop(driver);
    assert_eq!(
        trace()
            .iter()
            .filter(|call| **call == Call::Destroy(first_end))
            .count(),
        1
    );
    assert_eq!(
        trace()
            .iter()
            .filter(|call| **call == Call::Destroy(second_end))
            .count(),
        1
    );
}

#[test]
fn stream_idle_untimed_batch_has_no_boundary_gap() {
    let mut driver = recording_driver(true);
    driver.begin_stream_idle();
    submit_kernel(&mut driver).unwrap();
    driver.sync().unwrap();
    submit_kernel(&mut driver).unwrap();
    driver.sync().unwrap();
    assert_eq!(driver.last_stream_gap_ns(), None);
    driver.end_stream_idle();
}

#[test]
fn current_context_cache_switches_and_retries_failures() {
    forget_current();
    let first = recording_driver(false);
    let mut second = recording_driver(false);
    second.bound.as_mut().unwrap().context = Opaque(std::ptr::without_provenance_mut(0x201));
    first.current().unwrap();
    first.current().unwrap();
    second.current().unwrap();
    second.current().unwrap();
    first.current().unwrap();
    assert_eq!(
        RECORDING.with_borrow(|api| api.contexts.clone()),
        [0x200, 0x201, 0x200]
    );
    RECORDING.with_borrow_mut(|api| api.fail_context = true);
    assert!(second.current().is_err());
    RECORDING.with_borrow_mut(|api| api.fail_context = false);
    second.current().unwrap();
    assert_eq!(
        RECORDING.with_borrow(|api| api.contexts.clone()),
        [0x200, 0x201, 0x200, 0x201, 0x201]
    );
    drop(first);
    // Releasing any context invalidates the cache, even if another is current.
    let calls = RECORDING.with_borrow(|api| api.contexts.len());
    second.current().unwrap();
    assert_eq!(RECORDING.with_borrow(|api| api.contexts.len()), calls + 1);
    assert_eq!(
        RECORDING.with_borrow(|api| api.contexts.last().copied()),
        Some(0x201)
    );
}

#[test]
fn current_context_cache_rebinds_recycled_address_after_remote_drop() {
    forget_current();
    let first = recording_driver(false);
    first.current().unwrap();
    std::thread::spawn(move || drop(first)).join().unwrap();
    let replacement = recording_driver(false);
    replacement.current().unwrap();
    replacement.current().unwrap();
    assert_eq!(RECORDING.with_borrow(|api| api.contexts.clone()), [0x200]);
}

#[test]
fn current_context_cache_uncacheable_keys_and_exhaustion() {
    let counter = AtomicU64::new(u64::MAX);
    assert_eq!(allocate_retain_id_from(&counter), u64::MAX);
    assert_eq!(allocate_retain_id_from(&counter), 0);
    assert_eq!(allocate_retain_id_from(&counter), 0);

    forget_current();
    let driver = recording_driver(false);
    let api = driver.loaded.as_ref().unwrap().api;
    let context = driver.bound.as_ref().unwrap().context.0;
    for _ in 0..2 {
        assert_eq!(make_current(&api, context, 0), CUDA_SUCCESS);
        assert_eq!(make_current(&api, std::ptr::null_mut(), 1), CUDA_SUCCESS);
    }
    assert_eq!(
        RECORDING.with_borrow(|api| api.contexts.clone()),
        [0x200, 0, 0x200, 0]
    );
}

#[test]
fn peer_event_pool_caps_free_events_ignores_double_release_and_destroys_once() {
    let mut driver = recording_driver(true);
    clear_trace();

    // Record more concurrent events than MAX_FREE_EVENTS, then release most of
    // them while leaving one active to verify Drop destroys both maps once.
    let total = MAX_FREE_EVENTS + 12;
    let mut recorded = Vec::with_capacity(total);
    for _ in 0..total {
        recorded.push(driver.record_event().unwrap());
    }
    assert_eq!(driver.order_events.len(), total);
    assert!(driver.free_events.is_empty());

    let keep_active = recorded.pop().unwrap();
    for event in &recorded {
        driver.release_event(*event);
    }
    // Releasing an already-released or unknown event must be a harmless no-op.
    driver.release_event(recorded[0]);
    driver.release_event(StreamEvent(0xdead_beef));

    assert_eq!(driver.order_events.len(), 1);
    assert_eq!(driver.free_events.len(), MAX_FREE_EVENTS);

    let excess = recorded.len() - MAX_FREE_EVENTS;
    let destroyed_on_release: Vec<usize> = trace()
        .into_iter()
        .filter_map(|call| match call {
            Call::Destroy(id) => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(
        destroyed_on_release.len(),
        excess,
        "releasing past MAX_FREE_EVENTS must destroy excess CUevents immediately"
    );

    // Drop destroys all pooled events plus the one active event without double-destroying.
    drop(driver);
    let all_destroyed: Vec<usize> = trace()
        .into_iter()
        .filter_map(|call| match call {
            Call::Destroy(id) => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(all_destroyed.len(), total);
    let unique: BTreeSet<usize> = all_destroyed.iter().copied().collect();
    assert_eq!(
        unique.len(),
        total,
        "every CUevent must be destroyed exactly once"
    );
    assert!(unique.contains(&(keep_active.0 as usize)));
}

#[test]
fn wait_event_orders_transfer_stream_before_subsequent_write_async() {
    let mut driver = recording_driver(true);
    let peer_done = StreamEvent(0x77);
    clear_trace();

    driver.wait_event(peer_done).unwrap();
    driver.write_async(INPUT, 0, &[1, 2, 3, 4]).unwrap();

    let calls = trace();
    let compute_wait = calls
        .iter()
        .position(|call| *call == Call::Wait(0, 0x77, 0))
        .expect("compute stream must wait on peer consumer event");
    let transfer_wait = calls
        .iter()
        .position(|call| *call == Call::Wait(TRANSFER, 0x77, 0))
        .expect("transfer stream must wait on peer consumer event");
    let upload = calls
        .iter()
        .position(|call| matches!(call, Call::Upload(INPUT_PTR, _, TRANSFER)))
        .expect("write_async upload on transfer stream");
    assert!(compute_wait < transfer_wait);
    assert!(
        transfer_wait < upload,
        "transfer stream must wait on peer consumer event before write_async overwrites source"
    );
}

#[path = "system_peer_probe_test.rs"]
mod peer_probe_tests;
