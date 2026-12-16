//! Exercise directed link probing through the production CUDA API table.
use super::*;

#[derive(Default)]
struct Probe {
    current: usize,
    context_calls: usize,
    fail_context_at: usize,
    free_calls: usize,
    fail_free_at: usize,
    next: u64,
    allocations: BTreeMap<u64, (usize, Vec<u8>)>,
    drop_direction: Option<(usize, usize)>,
    corrupt_copy: bool,
    fail_copy: bool,
    fail_stage: usize,
    unsupported: bool,
    enable_status: CuResult,
    allocations_attempted: usize,
    uploads_attempted: usize,
    copies: Vec<(usize, usize)>,
    submissions: Vec<(usize, u64, usize, u64, usize, usize, usize)>,
}
thread_local! { static PROBE: RefCell<Probe> = RefCell::new(Probe::default()); }

unsafe extern "C" fn set_current(context: *mut c_void) -> CuResult {
    PROBE.with_borrow_mut(|p| {
        p.context_calls += 1;
        if p.context_calls == p.fail_context_at {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
        p.current = context as usize;
        CUDA_SUCCESS
    })
}
unsafe extern "C" fn device_get(out: *mut CuDevice, ordinal: i32) -> CuResult {
    unsafe { out.write(ordinal) };
    CUDA_SUCCESS
}
unsafe extern "C" fn can_access(out: *mut i32, _: CuDevice, _: CuDevice) -> CuResult {
    unsafe { out.write(i32::from(!PROBE.with_borrow(|p| p.unsupported))) };
    CUDA_SUCCESS
}
unsafe extern "C" fn enable(_: *mut c_void, _: u32) -> CuResult {
    PROBE.with_borrow(|p| p.enable_status)
}
unsafe extern "C" fn alloc(out: *mut CuDevicePtr, size: usize) -> CuResult {
    let ptr = PROBE.with_borrow_mut(|p| {
        p.allocations_attempted += 1;
        if p.fail_stage == p.allocations_attempted {
            return 0;
        }
        p.next += 1;
        let ptr = p.next * 0x1000;
        p.allocations.insert(ptr, (p.current, vec![0; size]));
        ptr
    });
    if ptr == 0 {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    unsafe { out.write(ptr) };
    CUDA_SUCCESS
}
unsafe extern "C" fn free(ptr: CuDevicePtr) -> CuResult {
    PROBE.with_borrow_mut(|p| {
        p.free_calls += 1;
        if p.free_calls == p.fail_free_at {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let (owner, _) = p.allocations.remove(&ptr).expect("live allocation");
        assert_eq!(owner, p.current);
        CUDA_SUCCESS
    })
}
unsafe extern "C" fn htod(ptr: CuDevicePtr, bytes: *const c_void, len: usize) -> CuResult {
    let fail = PROBE.with_borrow_mut(|p| {
        p.uploads_attempted += 1;
        p.fail_stage == 2 + p.uploads_attempted
    });
    if fail {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let data = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), len) };
    PROBE.with_borrow_mut(|p| {
        let (owner, buf) = p.allocations.get_mut(&ptr).unwrap();
        assert_eq!(*owner, p.current);
        buf.copy_from_slice(data);
    });
    CUDA_SUCCESS
}
unsafe extern "C" fn dtoh(bytes: *mut c_void, ptr: CuDevicePtr, len: usize) -> CuResult {
    if PROBE.with_borrow(|p| p.fail_stage == 6) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    PROBE.with_borrow(|p| {
        let (owner, buf) = &p.allocations[&ptr];
        assert_eq!(*owner, p.current);
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), bytes.cast::<u8>(), len) };
    });
    CUDA_SUCCESS
}
unsafe extern "C" fn copy(
    dst: CuDevicePtr,
    dst_ctx: *mut c_void,
    src: CuDevicePtr,
    src_ctx: *mut c_void,
    _: usize,
    _: CuStream,
) -> CuResult {
    PROBE.with_borrow_mut(|p| {
        let pair = (src_ctx as usize, dst_ctx as usize);
        assert_eq!(p.current, pair.1);
        assert_eq!(p.allocations[&src].0, pair.0);
        assert_eq!(p.allocations[&dst].0, pair.1);
        p.copies.push(pair);
        if p.fail_copy {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if p.drop_direction != Some(pair) {
            let data = p.allocations[&src].1.clone();
            let destination = &mut p.allocations.get_mut(&dst).unwrap().1;
            *destination = data;
            if p.corrupt_copy {
                destination[31] ^= 1;
            }
        }
        CUDA_SUCCESS
    })
}

unsafe extern "C" fn probe_sync() -> CuResult {
    if PROBE.with_borrow(|p| p.fail_stage == 5) {
        CUDA_ERROR_INVALID_VALUE
    } else {
        CUDA_SUCCESS
    }
}

fn driver() -> SystemCudaDriver {
    PROBE.with_borrow_mut(|p| *p = Probe::default());
    let mut driver = recording_driver(false);
    driver.buffers.clear();
    let api = &mut driver.loaded.as_mut().unwrap().api;
    api.cu_ctx_set_current = set_current;
    api.cu_ctx_synchronize = probe_sync;
    api.cu_device_get = device_get;
    api.cu_device_can_access_peer = can_access;
    api.cu_ctx_enable_peer_access = enable;
    api.cu_mem_alloc = alloc;
    api.cu_mem_free = free;
    api.cu_memcpy_htod = htod;
    api.cu_memcpy_dtoh = dtoh;
    api.cu_memcpy_peer_async = copy;
    forget_current();
    driver
}

#[test]
fn directed_probe_bypasses_same_device_and_unsupported_links() {
    let mut driver = driver();
    assert_eq!(
        driver
            .link_to_peer(PeerEndpoint {
                device: 0,
                context: 0x200
            })
            .unwrap(),
        PeerLinkClass::SameDevice
    );
    PROBE.with_borrow_mut(|p| p.unsupported = true);
    let other = PeerEndpoint {
        device: 1,
        context: 0x300,
    };
    assert_eq!(
        driver.link_to_peer(other).unwrap(),
        PeerLinkClass::HostStaged
    );
    PROBE.with_borrow_mut(|p| {
        p.unsupported = false;
        p.enable_status = CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
    });
    assert_eq!(
        driver.link_to_peer(other).unwrap(),
        PeerLinkClass::HostStaged
    );
    PROBE.with_borrow(|p| assert!(p.copies.is_empty()));
}

#[test]
fn directed_probe_rejects_silent_copy_loss_and_keeps_working_direction() {
    let mut driver = driver();
    let other = PeerEndpoint {
        device: 1,
        context: 0x300,
    };
    PROBE.with_borrow_mut(|p| p.drop_direction = Some((0x300, 0x200)));
    assert_eq!(
        driver.link_to_peer(other).unwrap(),
        PeerLinkClass::HostStaged
    );
    driver.bound.as_mut().unwrap().context = Opaque(0x300_usize as *mut c_void);
    driver.bound.as_mut().unwrap().device = 1;
    driver.bound.as_mut().unwrap().retain_id = allocate_retain_id();
    let reverse = PeerEndpoint {
        device: 0,
        context: 0x200,
    };
    assert_eq!(driver.link_to_peer(reverse).unwrap(), PeerLinkClass::Peer);
    PROBE.with_borrow(|p| {
        assert_eq!(p.copies, [(0x300, 0x200), (0x200, 0x300)]);
        assert!(p.allocations.is_empty());
        assert_eq!(p.current, 0x300);
    });
}

#[test]
fn already_enabled_peer_still_requires_delivery_probe() {
    let mut driver = driver();
    PROBE.with_borrow_mut(|p| {
        p.enable_status = CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
        p.drop_direction = Some((0x300, 0x200));
    });
    assert_eq!(
        driver
            .link_to_peer(PeerEndpoint {
                device: 1,
                context: 0x300
            })
            .unwrap(),
        PeerLinkClass::HostStaged
    );
    PROBE.with_borrow(|p| assert_eq!(p.copies, [(0x300, 0x200)]));
}

#[test]
fn directed_probe_rejects_partially_corrupted_canary() {
    let mut driver = driver();
    PROBE.with_borrow_mut(|p| p.corrupt_copy = true);
    assert_eq!(
        driver
            .link_to_peer(PeerEndpoint {
                device: 1,
                context: 0x300
            })
            .unwrap(),
        PeerLinkClass::HostStaged
    );
    PROBE.with_borrow(|p| assert!(p.allocations.is_empty()));
}

#[test]
fn directed_probe_propagates_copy_error_and_frees_both_allocations() {
    let mut driver = driver();
    PROBE.with_borrow_mut(|p| p.fail_copy = true);
    assert!(
        driver
            .link_to_peer(PeerEndpoint {
                device: 1,
                context: 0x300
            })
            .is_err()
    );
    PROBE.with_borrow(|p| {
        assert!(p.allocations.is_empty());
        assert_eq!(p.current, 0x200);
    });
}

#[test]
fn directed_probe_cleans_up_after_each_setup_and_readback_failure() {
    for stage in 1..=6 {
        let mut driver = driver();
        PROBE.with_borrow_mut(|p| p.fail_stage = stage);
        assert!(
            driver
                .link_to_peer(PeerEndpoint {
                    device: 1,
                    context: 0x300
                })
                .is_err(),
            "stage {stage}"
        );
        PROBE.with_borrow(|p| {
            if stage == 5 {
                assert_eq!(p.allocations.len(), 2, "retain in-flight scratch");
            } else {
                assert!(p.allocations.is_empty(), "stage {stage}");
            }
            assert_eq!(p.current, 0x200, "stage {stage}");
        });
    }
}

#[test]
fn directed_probe_propagates_free_failures_and_attempts_both_cleanups() {
    for fail_at in 1..=2 {
        let mut driver = driver();
        PROBE.with_borrow_mut(|p| p.fail_free_at = fail_at);
        assert!(
            driver
                .link_to_peer(PeerEndpoint {
                    device: 1,
                    context: 0x300
                })
                .is_err()
        );
        PROBE.with_borrow(|p| {
            assert_eq!(p.free_calls, 2);
            assert_eq!(p.allocations.len(), 1);
            assert_eq!(p.current, 0x200);
        });
    }
}

#[test]
fn directed_probe_propagates_context_switch_failures() {
    for fail_at in 2..=5 {
        let mut driver = driver();
        PROBE.with_borrow_mut(|p| p.fail_context_at = fail_at);
        assert!(
            driver
                .link_to_peer(PeerEndpoint {
                    device: 1,
                    context: 0x300
                })
                .is_err(),
            "switch {fail_at}"
        );
        PROBE.with_borrow(|p| {
            assert_eq!(
                p.allocations.len(),
                usize::from(fail_at == 4),
                "switch {fail_at}"
            );
        });
    }
}

unsafe extern "C" fn submission_copy(
    dst: CuDevicePtr,
    dst_ctx: *mut c_void,
    src: CuDevicePtr,
    src_ctx: *mut c_void,
    len: usize,
    stream: CuStream,
) -> CuResult {
    RECORDING.with_borrow_mut(|api| api.calls.push(Call::PeerCopy));
    PROBE.with_borrow_mut(|p| {
        p.submissions.push((
            p.current,
            dst,
            dst_ctx as usize,
            src,
            src_ctx as usize,
            len,
            stream as usize,
        ));
        if p.fail_copy {
            CUDA_ERROR_INVALID_VALUE
        } else {
            CUDA_SUCCESS
        }
    })
}

fn submission_pair() -> (SystemCudaDriver, SystemCudaDriver) {
    PROBE.with_borrow_mut(|p| *p = Probe::default());
    let mut a = recording_driver(false);
    let mut b = recording_driver(false);
    for driver in [&mut a, &mut b] {
        let api = &mut driver.loaded.as_mut().unwrap().api;
        api.cu_ctx_set_current = set_current;
        api.cu_memcpy_peer_async = submission_copy;
        driver.set_gpu_timing(false);
    }
    b.bound.as_mut().unwrap().context = Opaque(0x300_usize as *mut c_void);
    b.bound.as_mut().unwrap().device = 1;
    b.bound.as_mut().unwrap().ordinal = 1;
    b.bound.as_mut().unwrap().retain_id = allocate_retain_id();
    forget_current();
    (a, b)
}

#[test]
fn cross_context_submission_uses_offsets_and_orders_both_directions() {
    let (mut a, mut b) = submission_pair();
    for reverse in [false, true] {
        let (from, to) = if reverse {
            (&mut b, &mut a)
        } else {
            (&mut a, &mut b)
        };
        let source = from.peer_source(INPUT, 1, 2).unwrap();
        let produced = from.record_event().unwrap();
        to.copy_from_peer(OUTPUT, 2, &source, Some(produced))
            .unwrap();
        let completed = to.record_event().unwrap();
        from.wait_event(completed).unwrap();
        from.release_event(produced);
        to.release_event(completed);
    }
    PROBE.with_borrow(|p| {
        assert_eq!(
            p.submissions,
            [
                (0x300, OUTPUT_PTR + 2, 0x300, INPUT_PTR + 1, 0x200, 2, 0),
                (0x200, OUTPUT_PTR + 2, 0x200, INPUT_PTR + 1, 0x300, 2, 0),
            ]
        )
    });
    assert_eq!(
        trace(),
        [
            Call::Record(1, 0),
            Call::Wait(0, 1, 0),
            Call::PeerCopy,
            Call::Record(2, 0),
            Call::Record(3, 0),
            Call::Wait(0, 3, 0),
            Call::Wait(TRANSFER, 3, 0),
            Call::Record(3, 0),
            Call::Wait(0, 3, 0),
            Call::PeerCopy,
            Call::Record(4, 0),
            Call::Record(1, 0),
            Call::Wait(0, 1, 0),
            Call::Wait(TRANSFER, 1, 0),
        ]
    );
}

#[test]
fn cross_context_submission_propagates_wait_and_copy_errors() {
    let (mut a, mut b) = submission_pair();
    let source = a.peer_source(INPUT, 1, 2).unwrap();
    let event = a.record_event().unwrap();
    RECORDING.with_borrow_mut(|api| api.fail_wait = true);
    assert!(b.copy_from_peer(OUTPUT, 2, &source, Some(event)).is_err());
    assert!(PROBE.with_borrow(|p| p.submissions.is_empty()));
    RECORDING.with_borrow_mut(|api| api.fail_wait = false);
    PROBE.with_borrow_mut(|p| p.fail_copy = true);
    assert!(b.copy_from_peer(OUTPUT, 2, &source, Some(event)).is_err());
    assert_eq!(PROBE.with_borrow(|p| p.submissions.len()), 1);
}

unsafe extern "C" fn staged_download(
    out: *mut c_void,
    source: CuDevicePtr,
    size: usize,
    _: CuStream,
) -> CuResult {
    let context = PROBE.with_borrow(|p| p.current);
    RECORDING.with_borrow_mut(|p| p.calls.push(Call::Download(source, size, context)));
    // SAFETY: `read` supplies a pinned destination of at least `size` bytes.
    unsafe { std::ptr::write_bytes(out, 0xa7, size) };
    CUDA_SUCCESS
}
unsafe extern "C" fn staged_upload(
    destination: CuDevicePtr,
    bytes: *const c_void,
    size: usize,
) -> CuResult {
    let context = PROBE.with_borrow(|p| p.current);
    // SAFETY: `write` supplies a live byte slice of `size` bytes.
    let data = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), size) }.to_vec();
    RECORDING.with_borrow_mut(|p| p.calls.push(Call::Upload(destination, data, context)));
    CUDA_SUCCESS
}

#[test]
fn host_staging_uses_source_and_destination_contexts() {
    let (mut a, mut b) = submission_pair();
    for driver in [&mut a, &mut b] {
        let api = &mut driver.loaded.as_mut().unwrap().api;
        api.cu_memcpy_dtoh_async = staged_download;
        api.cu_memcpy_htod = staged_upload;
    }
    for reverse in [false, true] {
        let (source, destination) = if reverse {
            (&mut b, &mut a)
        } else {
            (&mut a, &mut b)
        };
        let data = source.read(INPUT, 1, 2).unwrap();
        destination.write(OUTPUT, 2, &data).unwrap();
    }
    let transfers: Vec<_> = trace()
        .into_iter()
        .filter(|call| matches!(call, Call::Download(..) | Call::Upload(..)))
        .collect();
    assert_eq!(
        transfers,
        [
            Call::Download(INPUT_PTR + 1, 2, 0x200),
            Call::Upload(OUTPUT_PTR + 2, vec![0xa7; 2], 0x300),
            Call::Download(INPUT_PTR + 1, 2, 0x300),
            Call::Upload(OUTPUT_PTR + 2, vec![0xa7; 2], 0x200),
        ]
    );
}

#[test]
fn bidirectional_submissions_publish_producers_before_crossing_streams() {
    let (mut a, mut b) = submission_pair();
    let a_source = a.peer_source(INPUT, 0, 4).unwrap();
    let b_source = b.peer_source(INPUT, 0, 4).unwrap();
    let a_produced = a.record_event().unwrap();
    let b_produced = b.record_event().unwrap();
    b.copy_from_peer(OUTPUT, 0, &a_source, Some(a_produced))
        .unwrap();
    a.copy_from_peer(OUTPUT, 0, &b_source, Some(b_produced))
        .unwrap();
    let a_done = a.record_event().unwrap();
    let b_done = b.record_event().unwrap();
    b.wait_event(a_done).unwrap();
    a.wait_event(b_done).unwrap();
    assert_eq!(
        trace(),
        [
            Call::Record(1, 0),
            Call::Record(2, 0),
            Call::Wait(0, 1, 0),
            Call::PeerCopy,
            Call::Record(3, 0),
            Call::Wait(0, 2, 0),
            Call::PeerCopy,
            Call::Record(4, 0),
            Call::Record(5, 0),
            Call::Record(6, 0),
            Call::Wait(0, 5, 0),
            Call::Wait(TRANSFER, 5, 0),
            Call::Wait(0, 6, 0),
            Call::Wait(TRANSFER, 6, 0),
        ]
    );
}
