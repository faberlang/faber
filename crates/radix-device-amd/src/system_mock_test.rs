//! Exercise the system driver's production paths against a recording HIP
//! runtime, without `libamdhip64` or a GPU. The mock implements the HIP entry
//! points over host memory (copies and fills really happen; kernels are
//! recorded with the parameter bytes the driver passed), so the driver's
//! ordering, marshalling, accounting and teardown run for real.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "the mock's counters, ticks and device indexes are tiny test values"
)]

use super::*;
use crate::codeobject::tests::FIXTURE;
use crate::driver::BufferBinding;
use std::cell::RefCell;
use std::ffi::CString;

const STREAM: usize = 0x5000;
const GARBAGE: u8 = 0xaa;

#[derive(Clone, Debug, PartialEq, Eq)]
struct LaunchRecord {
    kernel: String,
    grid: [u32; 3],
    block: [u32; 3],
    stream: usize,
    params: Vec<Vec<u8>>,
    extra_null: bool,
}

#[derive(Default)]
struct Mock {
    devices: Vec<Vec<u8>>,
    can_access: bool,
    mem: BTreeMap<usize, Vec<u8>>,
    next_ptr: usize,
    log: Vec<String>,
    /// One-shot failures: call name to the `hipError_t` it returns once.
    fail: BTreeMap<&'static str, i32>,
    tick: u64,
    events: BTreeMap<usize, Option<u64>>,
    created_events: usize,
    next_handle: usize,
    image: Vec<u8>,
    modules: BTreeMap<usize, BTreeMap<String, Vec<usize>>>,
    functions: BTreeMap<usize, (usize, String)>,
    unloaded_modules: usize,
    launches: Vec<LaunchRecord>,
    current_device: i32,
    streams: usize,
    syncs: usize,
    peer_copies: Vec<(i32, i32, usize)>,
    dtod_copies: usize,
}

thread_local! {
    // Each test thread has its own mock even when tests run in parallel.
    static MOCK: RefCell<Mock> = RefCell::new(Mock::default());
}

fn with<T>(edit: impl FnOnce(&mut Mock) -> T) -> T {
    MOCK.with_borrow_mut(edit)
}

/// Log the call and return its injected failure, if any.
fn hit(name: &'static str) -> Option<i32> {
    with(|mock| {
        mock.log.push(name.to_owned());
        mock.fail.remove(name)
    })
}

macro_rules! guard {
    ($name:literal) => {
        if let Some(code) = hit($name) {
            return code;
        }
    };
}

fn region(mock: &mut Mock, pointer: usize, len: usize) -> Option<&mut [u8]> {
    let (&base, bytes) = mock.mem.range_mut(..=pointer).next_back()?;
    let start = pointer - base;
    bytes.get_mut(start..start.checked_add(len)?)
}

unsafe extern "C" fn init(_: u32) -> HipResult {
    guard!("hipInit");
    HIP_SUCCESS
}
unsafe extern "C" fn runtime_version(out: *mut i32) -> HipResult {
    // SAFETY: the driver passes a valid out-pointer.
    unsafe { *out = 60_443_484 };
    HIP_SUCCESS
}
unsafe extern "C" fn device_count(out: *mut i32) -> HipResult {
    guard!("hipGetDeviceCount");
    // SAFETY: valid out-pointer.
    unsafe { *out = with(|mock| mock.devices.len()) as i32 };
    HIP_SUCCESS
}
unsafe extern "C" fn set_device(device: HipDevice) -> HipResult {
    guard!("hipSetDevice");
    with(|mock| mock.current_device = device);
    HIP_SUCCESS
}
unsafe extern "C" fn device_properties(out: *mut c_void, device: HipDevice) -> HipResult {
    guard!("hipGetDeviceProperties");
    let block = with(|mock| mock.devices.get(device as usize).cloned());
    let Some(block) = block else {
        return HIP_ERROR_INVALID_DEVICE;
    };
    // SAFETY: the driver passes a zeroed block of PROPERTIES_BYTES.
    unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(), out.cast::<u8>(), block.len()) };
    HIP_SUCCESS
}
unsafe extern "C" fn pci_bus_id(out: *mut c_char, len: i32, device: HipDevice) -> HipResult {
    let text = CString::new(format!("0000:C{}:00.0", device + 1)).unwrap();
    let bytes = text.as_bytes_with_nul();
    assert!(bytes.len() <= len as usize);
    // SAFETY: the driver's buffer holds `len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().cast(), out, bytes.len()) };
    HIP_SUCCESS
}
unsafe extern "C" fn device_uuid(out: *mut [u8; 16], device: HipDevice) -> HipResult {
    // Device 0 has a UUID; device 1 reports zeros, as some consumer parts do.
    // SAFETY: valid out-pointer.
    unsafe { *out = if device == 0 { [0x11; 16] } else { [0; 16] } };
    HIP_SUCCESS
}
unsafe extern "C" fn device_synchronize() -> HipResult {
    guard!("hipDeviceSynchronize");
    HIP_SUCCESS
}
unsafe extern "C" fn stream_create(out: *mut HipStream, flags: u32) -> HipResult {
    guard!("hipStreamCreateWithFlags");
    assert_eq!(flags, HIP_STREAM_NON_BLOCKING);
    with(|mock| mock.streams += 1);
    // SAFETY: valid out-pointer.
    unsafe { *out = STREAM as HipStream };
    HIP_SUCCESS
}
unsafe extern "C" fn stream_destroy(_: HipStream) -> HipResult {
    guard!("hipStreamDestroy");
    with(|mock| mock.streams = mock.streams.saturating_sub(1));
    HIP_SUCCESS
}
unsafe extern "C" fn stream_synchronize(_: HipStream) -> HipResult {
    guard!("hipStreamSynchronize");
    with(|mock| mock.syncs += 1);
    HIP_SUCCESS
}
unsafe extern "C" fn stream_wait_event(_: HipStream, _: HipEvent, _: u32) -> HipResult {
    guard!("hipStreamWaitEvent");
    HIP_SUCCESS
}
unsafe extern "C" fn module_load(out: *mut *mut c_void, image: *const c_void) -> HipResult {
    guard!("hipModuleLoadData");
    // SAFETY: the driver passes the image it parsed, which starts with ELF.
    let magic = unsafe { std::slice::from_raw_parts(image.cast::<u8>(), 4) };
    assert_eq!(magic, b"\x7fELF");
    with(|mock| {
        let object = codeobject::parse(&mock.image).unwrap();
        mock.next_handle += 1;
        let handle = 0x7000 + mock.next_handle;
        let kernels = object
            .kernels
            .iter()
            .map(|(name, sig)| {
                (
                    name.clone(),
                    sig.param_sizes.iter().map(|size| *size as usize).collect(),
                )
            })
            .collect();
        mock.modules.insert(handle, kernels);
        // SAFETY: valid out-pointer.
        unsafe { *out = handle as *mut c_void };
        HIP_SUCCESS
    })
}
unsafe extern "C" fn module_unload(module: *mut c_void) -> HipResult {
    guard!("hipModuleUnload");
    with(|mock| {
        assert!(mock.modules.remove(&(module as usize)).is_some());
        mock.unloaded_modules += 1;
    });
    HIP_SUCCESS
}
unsafe extern "C" fn module_function(
    out: *mut *mut c_void,
    module: *mut c_void,
    name: *const c_char,
) -> HipResult {
    guard!("hipModuleGetFunction");
    // SAFETY: the driver passes a NUL-terminated name.
    let name = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    with(|mock| {
        let known = mock
            .modules
            .get(&(module as usize))
            .is_some_and(|kernels| kernels.contains_key(&name));
        if !known {
            return HIP_ERROR_NOT_FOUND;
        }
        mock.next_handle += 1;
        let handle = 0x9000 + mock.next_handle;
        mock.functions.insert(handle, (module as usize, name));
        // SAFETY: valid out-pointer.
        unsafe { *out = handle as *mut c_void };
        HIP_SUCCESS
    })
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn module_launch(
    function: *mut c_void,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    stream: HipStream,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> HipResult {
    guard!("hipModuleLaunchKernel");
    assert_eq!(shared, 0);
    with(|mock| {
        let (module, name) = mock.functions[&(function as usize)].clone();
        let sizes = mock.modules[&module][&name].clone();
        let mut captured = Vec::new();
        for (index, size) in sizes.iter().enumerate() {
            // SAFETY: the driver validated one pointer per explicit parameter,
            // each to at least `size` readable bytes.
            let bytes = unsafe {
                let pointer = *params.add(index);
                std::slice::from_raw_parts(pointer.cast::<u8>(), *size).to_vec()
            };
            captured.push(bytes);
        }
        mock.launches.push(LaunchRecord {
            kernel: name,
            grid: [gx, gy, gz],
            block: [bx, by, bz],
            stream: stream as usize,
            params: captured,
            extra_null: extra.is_null(),
        });
        HIP_SUCCESS
    })
}
unsafe extern "C" fn malloc(out: *mut *mut c_void, size: usize) -> HipResult {
    guard!("hipMalloc");
    with(|mock| {
        if mock.next_ptr == 0 {
            mock.next_ptr = 0x10_0000;
        }
        let pointer = mock.next_ptr;
        mock.next_ptr += size.div_ceil(256) * 256 + 256;
        // Fresh device memory is undefined: fill it with garbage so a missing
        // zeroing shows up.
        mock.mem.insert(pointer, vec![GARBAGE; size]);
        // SAFETY: valid out-pointer.
        unsafe { *out = pointer as *mut c_void };
        HIP_SUCCESS
    })
}
unsafe extern "C" fn free(pointer: *mut c_void) -> HipResult {
    guard!("hipFree");
    with(|mock| match mock.mem.remove(&(pointer as usize)) {
        Some(_) => HIP_SUCCESS,
        None => HIP_ERROR_INVALID_VALUE,
    })
}
unsafe extern "C" fn memcpy_htod(dst: *mut c_void, src: *mut c_void, size: usize) -> HipResult {
    guard!("hipMemcpyHtoD");
    htod(dst, src, size)
}
unsafe extern "C" fn memcpy_htod_async(
    dst: *mut c_void,
    src: *mut c_void,
    size: usize,
    stream: HipStream,
) -> HipResult {
    guard!("hipMemcpyHtoDAsync");
    assert_eq!(stream as usize, STREAM);
    htod(dst, src, size)
}
fn htod(dst: *mut c_void, src: *mut c_void, size: usize) -> HipResult {
    // SAFETY: the driver passes a host source of `size` readable bytes.
    let source = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), size) }.to_vec();
    with(|mock| match region(mock, dst as usize, size) {
        Some(target) => {
            target.copy_from_slice(&source);
            HIP_SUCCESS
        }
        None => HIP_ERROR_ILLEGAL_ADDRESS,
    })
}
unsafe extern "C" fn memcpy_dtoh_async(
    dst: *mut c_void,
    src: *mut c_void,
    size: usize,
    stream: HipStream,
) -> HipResult {
    guard!("hipMemcpyDtoHAsync");
    assert_eq!(stream as usize, STREAM);
    let bytes = with(|mock| region(mock, src as usize, size).map(|bytes| bytes.to_vec()));
    let Some(bytes) = bytes else {
        return HIP_ERROR_ILLEGAL_ADDRESS;
    };
    // SAFETY: the driver passes a host destination of `size` writable bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.cast::<u8>(), size) };
    HIP_SUCCESS
}
unsafe extern "C" fn memcpy_dtod_async(
    dst: *mut c_void,
    src: *mut c_void,
    size: usize,
    _: HipStream,
) -> HipResult {
    guard!("hipMemcpyDtoDAsync");
    device_copy(dst, src, size);
    with(|mock| mock.dtod_copies += 1);
    HIP_SUCCESS
}
fn device_copy(dst: *mut c_void, src: *mut c_void, size: usize) {
    with(|mock| {
        let bytes = region(mock, src as usize, size).map(|bytes| bytes.to_vec());
        if let (Some(bytes), Some(target)) = (bytes, region(mock, dst as usize, size)) {
            target.copy_from_slice(&bytes);
        }
    });
}
unsafe extern "C" fn memcpy_peer_async(
    dst: *mut c_void,
    dst_device: HipDevice,
    src: *mut c_void,
    src_device: HipDevice,
    size: usize,
    _: HipStream,
) -> HipResult {
    guard!("hipMemcpyPeerAsync");
    device_copy(dst, src, size);
    with(|mock| mock.peer_copies.push((src_device, dst_device, size)));
    HIP_SUCCESS
}
unsafe extern "C" fn memset_d8_async(
    dst: *mut c_void,
    value: u8,
    size: usize,
    stream: HipStream,
) -> HipResult {
    guard!("hipMemsetD8Async");
    assert_eq!(stream as usize, STREAM);
    with(|mock| match region(mock, dst as usize, size) {
        Some(target) => {
            target.fill(value);
            HIP_SUCCESS
        }
        None => HIP_ERROR_ILLEGAL_ADDRESS,
    })
}
unsafe extern "C" fn can_access_peer(out: *mut i32, _: HipDevice, _: HipDevice) -> HipResult {
    // SAFETY: valid out-pointer.
    unsafe { *out = i32::from(with(|mock| mock.can_access)) };
    HIP_SUCCESS
}
unsafe extern "C" fn enable_peer_access(_: HipDevice, _: u32) -> HipResult {
    guard!("hipDeviceEnablePeerAccess");
    HIP_SUCCESS
}
unsafe extern "C" fn event_create(out: *mut HipEvent, _: u32) -> HipResult {
    guard!("hipEventCreateWithFlags");
    with(|mock| {
        mock.created_events += 1;
        let id = 0xe000 + mock.created_events;
        mock.events.insert(id, None);
        // SAFETY: valid out-pointer.
        unsafe { *out = id as HipEvent };
    });
    HIP_SUCCESS
}
unsafe extern "C" fn event_record(event: HipEvent, _: HipStream) -> HipResult {
    guard!("hipEventRecord");
    with(|mock| {
        mock.tick += 1;
        let tick = mock.tick;
        match mock.events.get_mut(&(event as usize)) {
            Some(slot) => {
                *slot = Some(tick);
                HIP_SUCCESS
            }
            None => HIP_ERROR_INVALID_VALUE,
        }
    })
}
unsafe extern "C" fn event_synchronize(_: HipEvent) -> HipResult {
    guard!("hipEventSynchronize");
    with(|mock| mock.syncs += 1);
    HIP_SUCCESS
}
unsafe extern "C" fn event_elapsed(out: *mut f32, start: HipEvent, end: HipEvent) -> HipResult {
    guard!("hipEventElapsedTime");
    with(|mock| {
        let ticks = |event: HipEvent| mock.events.get(&(event as usize)).copied().flatten();
        match (ticks(start), ticks(end)) {
            // A quarter millisecond per tick.
            (Some(start), Some(end)) => {
                // SAFETY: valid out-pointer.
                unsafe { *out = (end - start) as f32 * 0.25 };
                HIP_SUCCESS
            }
            _ => HIP_ERROR_INVALID_VALUE,
        }
    })
}
unsafe extern "C" fn event_destroy(event: HipEvent) -> HipResult {
    guard!("hipEventDestroy");
    with(|mock| match mock.events.remove(&(event as usize)) {
        Some(_) => HIP_SUCCESS,
        None => HIP_ERROR_INVALID_VALUE,
    })
}
unsafe extern "C" fn error_name(result: HipResult) -> *const c_char {
    if result == HIP_ERROR_ILLEGAL_ADDRESS {
        c"hipErrorIllegalAddress".as_ptr()
    } else {
        c"hipErrorTest".as_ptr()
    }
}
unsafe extern "C" fn error_string(_: HipResult) -> *const c_char {
    c"mock failure".as_ptr()
}

fn mock_api() -> Api {
    Api {
        hip_init: init,
        hip_runtime_get_version: runtime_version,
        hip_get_device_count: device_count,
        hip_set_device: set_device,
        hip_get_device_properties: device_properties,
        hip_device_get_pci_bus_id: pci_bus_id,
        hip_device_get_uuid: Some(device_uuid),
        hip_device_synchronize: device_synchronize,
        hip_stream_create_with_flags: stream_create,
        hip_stream_destroy: stream_destroy,
        hip_stream_synchronize: stream_synchronize,
        hip_stream_wait_event: stream_wait_event,
        hip_module_load_data: module_load,
        hip_module_unload: module_unload,
        hip_module_get_function: module_function,
        hip_module_launch_kernel: module_launch,
        hip_malloc: malloc,
        hip_free: free,
        hip_memcpy_htod: memcpy_htod,
        hip_memcpy_htod_async: memcpy_htod_async,
        hip_memcpy_dtoh_async: memcpy_dtoh_async,
        hip_memcpy_dtod_async: memcpy_dtod_async,
        hip_memcpy_peer_async: memcpy_peer_async,
        hip_memset_d8_async: memset_d8_async,
        hip_device_can_access_peer: can_access_peer,
        hip_device_enable_peer_access: enable_peer_access,
        hip_event_create_with_flags: event_create,
        hip_event_record: event_record,
        hip_event_synchronize: event_synchronize,
        hip_event_elapsed_time: event_elapsed,
        hip_event_destroy: event_destroy,
        hip_get_error_name: Some(error_name),
        hip_get_error_string: Some(error_string),
    }
}

/// A driver over the mock with two devices (an MI300-class gfx942 with a
/// 64-lane wavefront, then an RDNA3 gfx1100 with 32), not yet bound.
fn unbound_driver() -> SystemAmdDriver {
    MOCK.with_borrow_mut(|mock| {
        *mock = Mock::default();
        mock.devices = vec![
            tests::properties_block("gfx942", 64, 9),
            tests::properties_block("gfx1100", 32, 11),
        ];
        mock.image = FIXTURE.to_vec();
    });
    let mut driver = SystemAmdDriver::new();
    driver.loaded = Some(Loaded {
        api: mock_api(),
        _library: None,
    });
    driver
}

fn bound_driver() -> SystemAmdDriver {
    let mut driver = unbound_driver();
    driver.bind(0).unwrap();
    driver
}

fn loaded_scale(driver: &mut SystemAmdDriver) -> LoadedModule {
    driver
        .load_module(FIXTURE, &["scale".to_owned(), "noop".to_owned()])
        .unwrap()
}

fn log_count(name: &str) -> usize {
    with(|mock| mock.log.iter().filter(|call| *call == name).count())
}

fn binding(handle: HandleId, offset: u64, span: u64) -> DriverArg<'static> {
    DriverArg::Buffer(BufferBinding {
        handle,
        offset,
        span,
    })
}

#[test]
fn discovery_describes_every_device_from_its_property_block() {
    let mut driver = unbound_driver();
    let devices = driver.discover().unwrap();
    assert_eq!(devices.len(), 2);
    let (cdna, rdna) = (&devices[0], &devices[1]);
    assert_eq!(cdna.gcn_arch, "gfx942");
    assert_eq!(cdna.warp_size, 64, "gfx942 reports a 64-lane wavefront");
    assert_eq!(rdna.gcn_arch, "gfx1100");
    assert_eq!(rdna.warp_size, 32, "RDNA reports 32");
    assert_eq!(cdna.name, "AMD Instinct MI300X");
    assert_eq!(cdna.compute_units, 304);
    assert_eq!(cdna.total_bytes, 192 << 30);
    assert_eq!(cdna.pci_bus_id, "0000:c1:00.0", "PCI ids are lowercase");
    assert_eq!(rdna.pci_bus_id, "0000:c2:00.0");
    assert_eq!(cdna.uuid, "11111111-1111-1111-1111-111111111111");
    assert_eq!(rdna.uuid, "", "an all-zero UUID is not a device fact");
    assert_eq!(cdna.driver_version, 60_443_484);
    assert!(cdna.degraded.is_none() && rdna.degraded.is_none());
    assert_eq!(driver.bound_ordinal(), None, "discovery binds nothing");
}

#[test]
fn a_layout_the_binding_does_not_know_degrades_the_device_instead_of_describing_it() {
    let mut driver = unbound_driver();
    with(|mock| mock.devices[0] = vec![0; PROPERTIES_BYTES]);
    let devices = driver.discover().unwrap();
    assert!(devices[0].degraded.is_some(), "{:?}", devices[0]);
    assert_eq!(devices[0].warp_size, 0);
    assert!(devices[1].degraded.is_none());
}

#[test]
fn a_runtime_failure_at_discovery_carries_the_driver_call_and_runtime_detail() {
    let mut driver = unbound_driver();
    with(|mock| mock.fail.insert("hipGetDeviceCount", HIP_ERROR_NO_DEVICE));
    let error = driver.discover().unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Unavailable);
    assert_eq!(error.result, Some(HIP_ERROR_NO_DEVICE));
    assert!(
        error
            .args
            .contains(&("driver_call", "hipGetDeviceCount".to_owned()))
    );
    assert!(
        error
            .args
            .contains(&("driver_error_string", "mock failure".to_owned()))
    );
}

#[test]
fn bind_takes_one_device_makes_it_current_and_owns_a_stream() {
    let mut driver = unbound_driver();
    driver.bind(1).unwrap();
    assert_eq!(driver.bound_ordinal(), Some(1));
    assert_eq!(with(|mock| (mock.current_device, mock.streams)), (1, 1));
    assert_eq!(
        driver.bind(0).unwrap_err().class,
        AmdErrorClass::Rejected,
        "exactly one device per driver"
    );
    assert_eq!(
        bound_driver_for(5).unwrap_err().class,
        AmdErrorClass::Rejected,
        "no such ordinal"
    );
    let endpoint = driver.peer_endpoint().unwrap();
    assert_eq!(endpoint.device, 1);
}

fn bound_driver_for(ordinal: u32) -> AmdResult<()> {
    let mut driver = SystemAmdDriver::new();
    driver.loaded = Some(Loaded {
        api: mock_api(),
        _library: None,
    });
    driver.bind(ordinal)
}

#[test]
fn alloc_zeroes_on_the_device_without_uploading_zeros() {
    let mut driver = bound_driver();
    let buffer = driver.alloc(64).unwrap();
    assert_eq!(
        log_count("hipMemsetD8Async"),
        1,
        "zeroed by a device-side fill"
    );
    assert_eq!(log_count("hipMemcpyHtoD"), 0);
    assert_eq!(log_count("hipMemcpyHtoDAsync"), 0);
    assert_eq!(
        driver.read(buffer, 0, 64).unwrap(),
        vec![0; 64],
        "the runtime's fresh memory is garbage; the fill makes it zero"
    );
    assert_eq!(driver.counters().buffer_allocations, 1);
}

#[test]
fn zero_length_allocations_are_backed_by_a_byte_and_read_as_empty() {
    let mut driver = bound_driver();
    let empty = driver.alloc(0).unwrap();
    assert_eq!(log_count("hipMemsetD8Async"), 0);
    assert_eq!(driver.read(empty, 0, 0).unwrap(), Vec::<u8>::new());
    assert_eq!(
        driver.read(empty, 0, 1).unwrap_err().class,
        AmdErrorClass::Rejected
    );
    driver.release(empty).unwrap();
}

#[test]
fn out_of_memory_is_classified_and_leaves_the_driver_usable() {
    let mut driver = bound_driver();
    with(|mock| mock.fail.insert("hipMalloc", HIP_ERROR_OUT_OF_MEMORY));
    assert_eq!(
        driver.alloc(1 << 30).unwrap_err().class,
        AmdErrorClass::OutOfMemory
    );
    driver.alloc(16).unwrap();
}

#[test]
fn writes_and_reads_round_trip_and_are_range_checked() {
    let mut driver = bound_driver();
    let buffer = driver.alloc(32).unwrap();
    driver.write(buffer, 8, &[1, 2, 3, 4]).unwrap();
    assert_eq!(
        driver.read(buffer, 6, 8).unwrap(),
        vec![0, 0, 1, 2, 3, 4, 0, 0]
    );
    assert_eq!(
        driver.write(buffer, 30, &[0; 4]).unwrap_err().class,
        AmdErrorClass::Rejected
    );
    assert_eq!(
        driver.read(buffer, 33, 0).unwrap_err().class,
        AmdErrorClass::Rejected
    );
    assert_eq!(
        driver.read(buffer, u64::MAX, 2).unwrap_err().class,
        AmdErrorClass::Rejected
    );
    assert_eq!(
        driver.read(HandleId(999), 0, 1).unwrap_err().class,
        AmdErrorClass::InvalidHandle
    );
}

#[test]
fn write_async_owns_its_bytes_and_does_not_wait() {
    let mut driver = bound_driver();
    let buffer = driver.alloc(16).unwrap();
    let mut source = vec![9_u8, 8, 7, 6];
    driver.write_async(buffer, 4, &source).unwrap();
    source.fill(0); // the caller may reuse its slice at once
    assert_eq!(
        log_count("hipStreamSynchronize"),
        0,
        "an async upload never waits"
    );
    assert_eq!(driver.counters().async_writes, 1);
    assert_eq!(driver.counters().blocking_waits, 0);
    assert_eq!(driver.read(buffer, 4, 4).unwrap(), vec![9, 8, 7, 6]);
    assert!(
        driver.staged.is_empty(),
        "staging is released once the stream is idle"
    );
}

#[test]
fn a_real_code_object_marshals_only_explicit_parameters_into_the_launch() {
    let mut driver = bound_driver();
    let module = loaded_scale(&mut driver);
    assert_eq!(module.entries["scale"].param_sizes, [8, 8, 4, 8]);
    assert_eq!(
        log_count("hipModuleGetFunction"),
        2,
        "entries resolve once, at load"
    );
    let input = driver.alloc(1024).unwrap();
    let output = driver.alloc(1024).unwrap();
    let n = 256_u32.to_ne_bytes();
    let extent = 0x0102_0304_0506_0708_u64.to_ne_bytes();
    driver
        .launch(
            module.id,
            "scale",
            &[
                binding(output, 256, 512),
                binding(input, 0, 1024),
                DriverArg::Bytes(&n),
                DriverArg::Bytes(&extent),
            ],
            [4, 2, 1],
            [64, 1, 1],
        )
        .unwrap();
    let launch = with(|mock| mock.launches[0].clone());
    assert_eq!(launch.kernel, "scale");
    assert_eq!((launch.grid, launch.block), ([4, 2, 1], [64, 1, 1]));
    assert_eq!(launch.stream, STREAM);
    assert!(launch.extra_null, "explicit kernelParams, no `extra` blob");
    assert_eq!(launch.params.len(), 4);
    let base = |handle| driver.buffers[&handle].pointer;
    assert_eq!(
        launch.params[0],
        (base(output) + 256).to_ne_bytes().to_vec()
    );
    assert_eq!(launch.params[1], base(input).to_ne_bytes().to_vec());
    assert_eq!(launch.params[2], n.to_vec());
    assert_eq!(launch.params[3], extent.to_vec());
    assert_eq!(driver.counters().launches, 1);
    assert_eq!(driver.counters().command_submits, 0, "a launch never waits");
}

#[test]
fn launch_checks_run_before_anything_reaches_the_runtime() {
    let mut driver = bound_driver();
    let module = loaded_scale(&mut driver);
    let buffer = driver.alloc(64).unwrap();
    let n = 4_u32.to_ne_bytes();
    let extent = 4_u64.to_ne_bytes();
    let good = [
        binding(buffer, 0, 64),
        binding(buffer, 0, 64),
        DriverArg::Bytes(&n),
        DriverArg::Bytes(&extent),
    ];
    let launch = |driver: &mut SystemAmdDriver, args: &[DriverArg<'_>], grid, block| {
        driver.launch(module.id, "scale", args, grid, block)
    };
    // Arity.
    assert_eq!(
        launch(&mut driver, &good[..3], [1; 3], [1; 3])
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    // Width: a 4-byte extent for the 8-byte parameter.
    let narrow = [good[0], good[1], good[2], DriverArg::Bytes(&n)];
    assert_eq!(
        launch(&mut driver, &narrow, [1; 3], [1; 3])
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    // Range and alignment.
    let past = [binding(buffer, 16, 64), good[1], good[2], good[3]];
    assert_eq!(
        launch(&mut driver, &past, [1; 3], [1; 3])
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    let misaligned = [binding(buffer, 4, 8), good[1], good[2], good[3]];
    assert_eq!(
        launch(&mut driver, &misaligned, [1; 3], [1; 3])
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    // Geometry and entry.
    assert_eq!(
        launch(&mut driver, &good, [0, 1, 1], [1; 3])
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    assert_eq!(
        launch(&mut driver, &good, [1; 3], [1, 0, 1])
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    assert_eq!(
        driver
            .launch(module.id, "absent", &good, [1; 3], [1; 3])
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    assert_eq!(
        driver
            .launch(HandleId(77), "scale", &good, [1; 3], [1; 3])
            .unwrap_err()
            .class,
        AmdErrorClass::InvalidHandle
    );
    assert_eq!(log_count("hipModuleLaunchKernel"), 0);
    assert_eq!(driver.pending, 0);
    launch(&mut driver, &good, [1; 3], [1; 3]).unwrap();
    assert_eq!(log_count("hipModuleLaunchKernel"), 1);
}

#[test]
fn a_code_object_for_another_processor_never_reaches_the_runtime() {
    let mut driver = unbound_driver();
    driver.bind(1).unwrap(); // gfx1100
    let error = driver
        .load_module(FIXTURE, &["scale".to_owned()])
        .unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    assert!(
        error
            .args
            .contains(&("code_object_processor", "gfx942".to_owned()))
    );
    assert!(
        error
            .args
            .contains(&("device_processor", "gfx1100".to_owned()))
    );
    assert_eq!(log_count("hipModuleLoadData"), 0);
}

#[test]
fn a_non_code_object_image_and_a_missing_entry_are_rejected_without_leaking() {
    let mut driver = bound_driver();
    let text = driver
        .load_module(b".version 8.7\n.target sm_80\n", &["scale".to_owned()])
        .unwrap_err();
    assert_eq!(text.class, AmdErrorClass::Rejected);
    let missing = driver
        .load_module(FIXTURE, &["scale".to_owned(), "absent".to_owned()])
        .unwrap_err();
    assert_eq!(missing.class, AmdErrorClass::Rejected);
    assert_eq!(
        log_count("hipModuleLoadData"),
        0,
        "signatures resolve before the load"
    );
    // An entry the metadata lists but the runtime cannot find: the module is
    // unloaded, not leaked.
    with(|mock| {
        mock.fail
            .insert("hipModuleGetFunction", HIP_ERROR_NOT_FOUND)
    });
    let lost = driver
        .load_module(FIXTURE, &["scale".to_owned()])
        .unwrap_err();
    assert_eq!(lost.class, AmdErrorClass::Rejected);
    assert_eq!(
        with(|mock| (mock.modules.len(), mock.unloaded_modules)),
        (0, 1)
    );
}

#[test]
fn a_batch_of_launches_costs_one_wait_and_is_timed_per_launch() {
    let mut driver = bound_driver();
    let module = loaded_scale(&mut driver);
    for _ in 0..3 {
        driver
            .launch(module.id, "noop", &[], [1; 3], [64, 1, 1])
            .unwrap();
    }
    assert_eq!(driver.pending, 3);
    assert_eq!(log_count("hipStreamSynchronize"), 0);
    let buffer = driver.alloc(8).unwrap();
    driver.read(buffer, 0, 8).unwrap();
    let counters = driver.counters();
    assert_eq!(
        (
            counters.launches,
            counters.command_submits,
            counters.blocking_waits
        ),
        (3, 1, 1)
    );
    let timing = driver.last_step_gpu_timing().unwrap();
    assert_eq!(timing.launches.len(), 3);
    // Each launch is bracketed by two ticks of 0.25 ms: start, launch, end.
    for launch in &timing.launches {
        let launch = launch.unwrap();
        assert_eq!(launch.gpu_ns, 250_000);
        assert_eq!(launch.gpu_us, 250);
    }
    assert!(timing.wall_ns.is_some());
    assert_eq!(driver.gpu_timer_available(), Some(true));
    assert_eq!(
        with(|mock| mock.events.len()),
        0,
        "every timing event is destroyed once the batch retires"
    );
    // A second sync with nothing queued is free.
    let waits = log_count("hipStreamSynchronize");
    driver.sync().unwrap();
    assert_eq!(log_count("hipStreamSynchronize"), waits);
}

#[test]
fn a_failed_timing_event_leaves_that_launch_untimed_not_the_batch() {
    let mut driver = bound_driver();
    let module = loaded_scale(&mut driver);
    with(|mock| {
        mock.fail
            .insert("hipEventCreateWithFlags", HIP_ERROR_OUT_OF_MEMORY)
    });
    driver
        .launch(module.id, "noop", &[], [1; 3], [1; 3])
        .unwrap();
    driver
        .launch(module.id, "noop", &[], [1; 3], [1; 3])
        .unwrap();
    driver.sync().unwrap();
    let timing = driver.last_step_gpu_timing().unwrap();
    assert_eq!(timing.launches.len(), 2, "alignment is preserved");
    assert!(timing.launches[0].is_none());
    assert!(timing.launches[1].is_some());
    assert_eq!(driver.gpu_timer_available(), Some(false));
}

#[test]
fn a_rejected_launch_leaves_the_queue_alone_and_a_kernel_fault_is_context_loss() {
    let mut driver = bound_driver();
    let module = loaded_scale(&mut driver);
    driver
        .launch(module.id, "noop", &[], [1; 3], [1; 3])
        .unwrap();
    with(|mock| {
        mock.fail
            .insert("hipModuleLaunchKernel", HIP_ERROR_INVALID_CONFIGURATION)
    });
    let rejected = driver
        .launch(module.id, "noop", &[], [1; 3], [1 << 20, 1, 1])
        .unwrap_err();
    assert_eq!(rejected.class, AmdErrorClass::Rejected);
    assert_eq!(rejected.result, Some(HIP_ERROR_INVALID_CONFIGURATION));
    assert_eq!(driver.pending, 1, "the rejected launch queued nothing");
    assert_eq!(driver.step_events.len(), 1);
    // The earlier launch faults asynchronously and surfaces at the wait.
    with(|mock| {
        mock.fail
            .insert("hipStreamSynchronize", HIP_ERROR_ILLEGAL_ADDRESS)
    });
    let fault = driver.sync().unwrap_err();
    assert_eq!(fault.class, AmdErrorClass::ContextLost);
    assert_eq!(fault.result, Some(HIP_ERROR_ILLEGAL_ADDRESS));
    assert!(
        fault
            .args
            .contains(&("driver_call", "hipStreamSynchronize".to_owned()))
    );
    assert!(
        fault
            .args
            .contains(&("driver_error_name", "hipErrorIllegalAddress".to_owned()))
    );
    assert_eq!(fault.code(), crate::E_AMD_CONTEXT_LOST);
}

#[test]
fn async_readback_owns_its_bytes_and_waits_only_for_its_own_event() {
    let mut driver = bound_driver();
    let buffer = driver.alloc(16).unwrap();
    driver.write(buffer, 0, &[1, 2, 3, 4]).unwrap();
    let waits = log_count("hipStreamSynchronize");
    let transfer = driver.read_async(buffer, 0, 4).unwrap();
    assert_eq!(driver.counters().async_reads, 1);
    assert_eq!(
        log_count("hipStreamSynchronize"),
        waits,
        "enqueueing never waits"
    );
    // A later write does not disturb the bytes already requested.
    let bytes = driver.complete_readback(transfer).unwrap();
    assert_eq!(bytes, vec![1, 2, 3, 4]);
    assert_eq!(
        driver.complete_readback(transfer).unwrap_err().class,
        AmdErrorClass::InvalidHandle,
        "a token completes once"
    );
    let empty = driver.read_async(buffer, 4, 0).unwrap();
    assert_eq!(driver.complete_readback(empty).unwrap(), Vec::<u8>::new());
    assert_eq!(
        with(|mock| mock.events.len()),
        0,
        "no completion event leaks"
    );
}

#[test]
fn a_readback_retired_by_a_sync_does_not_leak_its_event() {
    let mut driver = bound_driver();
    let buffer = driver.alloc(8).unwrap();
    let transfer = driver.read_async(buffer, 0, 8).unwrap();
    driver.sync().unwrap();
    assert_eq!(with(|mock| mock.events.len()), 0);
    assert_eq!(driver.complete_readback(transfer).unwrap(), vec![0; 8]);
}

#[test]
fn clear_zeroes_a_dirty_buffer_on_the_device() {
    let mut driver = bound_driver();
    let buffer = driver.alloc(16).unwrap();
    driver.write(buffer, 0, &[5; 16]).unwrap();
    let fills = log_count("hipMemsetD8Async");
    driver.clear(buffer).unwrap();
    assert_eq!(log_count("hipMemsetD8Async"), fills + 1);
    assert_eq!(driver.read(buffer, 0, 16).unwrap(), vec![0; 16]);
    assert_eq!(
        driver.clear(HandleId(404)).unwrap_err().class,
        AmdErrorClass::InvalidHandle
    );
}

#[test]
fn release_retires_queued_work_then_frees_and_counts() {
    let mut driver = bound_driver();
    let module = loaded_scale(&mut driver);
    let buffer = driver.alloc(16).unwrap();
    driver
        .launch(module.id, "noop", &[], [1; 3], [1; 3])
        .unwrap();
    driver.release(buffer).unwrap();
    assert_eq!(
        driver.pending, 0,
        "a free waits for the work that may use it"
    );
    driver.release(module.id).unwrap();
    let counters = driver.counters();
    assert_eq!((counters.buffer_releases, counters.module_releases), (1, 1));
    assert_eq!(
        driver.release(buffer).unwrap_err().class,
        AmdErrorClass::InvalidHandle,
        "a released handle is dead"
    );
    assert_eq!(
        driver.read(buffer, 0, 0).unwrap_err().class,
        AmdErrorClass::InvalidHandle
    );
}

#[test]
fn dropping_the_driver_frees_buffers_modules_events_and_the_stream() {
    {
        let mut driver = bound_driver();
        let module = loaded_scale(&mut driver);
        let buffer = driver.alloc(32).unwrap();
        driver
            .launch(module.id, "noop", &[], [1; 3], [1; 3])
            .unwrap();
        driver.read_async(buffer, 0, 8).unwrap();
        let event = driver.record_event().unwrap();
        driver.release_event(event);
    }
    with(|mock| {
        assert!(mock.mem.is_empty(), "device memory is freed");
        assert!(mock.modules.is_empty(), "modules are unloaded");
        assert!(mock.events.is_empty(), "no event outlives the driver");
        assert_eq!(mock.streams, 0, "the stream is destroyed");
    });
}

#[test]
fn ordering_events_are_pooled_and_waited_on_the_stream() {
    let mut driver = bound_driver();
    let first = driver.record_event().unwrap();
    driver.wait_event(first).unwrap();
    assert!(
        driver.copies_pending,
        "a queued wait makes a sync meaningful"
    );
    driver.release_event(first);
    let second = driver.record_event().unwrap();
    assert_eq!(first, second, "a released event is reused");
    assert_eq!(with(|mock| mock.created_events), 1);
    // An unknown event is ignored on release rather than freed twice.
    driver.release_event(StreamEvent(0xdead));
    assert_eq!(driver.free_events.len(), 0);
}

#[test]
fn peer_links_classify_by_device_and_hardware_and_copies_pick_the_right_call() {
    // Same device, two drivers: the primary context is shared.
    let mut driver = bound_driver();
    let buffer = driver.alloc(16).unwrap();
    driver.write(buffer, 0, &[7; 16]).unwrap();
    let own = driver.peer_endpoint().unwrap();
    assert_eq!(driver.link_to_peer(own).unwrap(), PeerLinkClass::SameDevice);
    let source = driver.peer_source(buffer, 4, 8).unwrap();
    let destination = driver.alloc(16).unwrap();
    driver
        .copy_from_peer(destination, 0, &source, None)
        .unwrap();
    assert_eq!(
        with(|mock| (mock.dtod_copies, mock.peer_copies.len())),
        (1, 0)
    );
    assert_eq!(driver.read(destination, 0, 8).unwrap(), vec![7; 8]);

    // Another device: peer access only when the hardware has it.
    let other = PeerEndpoint {
        device: 1,
        context: 2,
    };
    assert_eq!(
        driver.link_to_peer(other).unwrap(),
        PeerLinkClass::HostStaged
    );
    with(|mock| mock.can_access = true);
    assert_eq!(driver.link_to_peer(other).unwrap(), PeerLinkClass::Peer);
    assert_eq!(log_count("hipDeviceEnablePeerAccess"), 1);
    let foreign = PeerSource {
        endpoint: other,
        address: source.address,
        len: 8,
    };
    driver
        .copy_from_peer(destination, 8, &foreign, None)
        .unwrap();
    assert_eq!(with(|mock| mock.peer_copies.clone()), vec![(1, 0, 8)]);
    assert_eq!(driver.counters().peer.copies, 2);
    assert_eq!(driver.counters().peer.bytes, 16);
    driver.sync().unwrap();
    assert_eq!(
        driver.counters().peer.timed,
        2,
        "dependency latency is measured"
    );

    // A driver with its links off host-stages everything.
    let mut staged = bound_driver().without_peer_links();
    let own = staged.peer_endpoint().unwrap();
    assert_eq!(staged.link_to_peer(own).unwrap(), PeerLinkClass::HostStaged);
}

#[test]
fn peer_copies_are_range_checked_on_both_ends() {
    let mut driver = bound_driver();
    let buffer = driver.alloc(16).unwrap();
    assert_eq!(
        driver.peer_source(buffer, 8, 16).unwrap_err().class,
        AmdErrorClass::Rejected
    );
    let source = driver.peer_source(buffer, 0, 16).unwrap();
    assert_eq!(
        driver
            .copy_from_peer(buffer, 8, &source, None)
            .unwrap_err()
            .class,
        AmdErrorClass::Rejected
    );
    assert_eq!(driver.counters().peer.copies, 0);
}

#[test]
fn an_unbound_driver_refuses_work_instead_of_guessing_a_device() {
    let mut driver = unbound_driver();
    assert_eq!(driver.alloc(8).unwrap_err().class, AmdErrorClass::Driver);
    assert_eq!(
        driver.sync().ok(),
        Some(()),
        "nothing queued, nothing to wait for"
    );
    assert!(driver.peer_endpoint().is_none());
}
