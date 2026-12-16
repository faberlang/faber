use super::*;
use std::time::Duration;

#[test]
fn a_machine_with_no_hip_runtime_fails_closed_at_discovery_with_a_clear_error() {
    // Candidates that cannot exist stand in for a machine without ROCm, so
    // the test means the same thing on every machine.
    let mut driver = SystemAmdDriver::new()
        .with_library_candidates(&["libamdhip64-absent.so", "/nonexistent/libamdhip64.so"]);
    let error = driver.discover().unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Unavailable);
    assert_eq!(error.code(), crate::E_AMD_UNAVAILABLE);
    assert!(error.args.contains(&("library", "libamdhip64".to_owned())));
    assert!(error.args.contains(&("installation", "ROCm".to_owned())));
    // Binding fails the same way and leaves the driver unbound.
    assert_eq!(
        driver.bind(0).unwrap_err().class,
        AmdErrorClass::Unavailable
    );
    assert_eq!(driver.bound_ordinal(), None);
    // Nothing else can run without a device.
    assert_eq!(driver.alloc(16).unwrap_err().class, AmdErrorClass::Driver);
}

#[test]
fn the_standard_library_names_cover_linux_installs() {
    for name in [
        "libamdhip64.so",
        "libamdhip64.so.6",
        "libamdhip64.so.7",
        "/opt/rocm/lib/libamdhip64.so",
    ] {
        assert!(LIBHIP_CANDIDATES.contains(&name), "{name}");
    }
}

#[test]
fn system_test_launch_event_resolution_keeps_origin_alive_and_destroys_each_event_once() {
    fn check(events: Vec<(Option<i32>, Option<i32>)>) -> Vec<Option<GpuLaunchTiming>> {
        let destroyed = std::cell::RefCell::new(Vec::new());
        let launches = SystemAmdDriver::resolve_launch_events(
            events.clone(),
            |start, end| {
                assert!(
                    !destroyed.borrow().contains(&start),
                    "elapsed query used destroyed start event {start}"
                );
                assert!(
                    !destroyed.borrow().contains(&end),
                    "elapsed query used destroyed end event {end}"
                );
                Some(u64::try_from(end - start).unwrap() * 1_000)
            },
            |event| destroyed.borrow_mut().push(event),
        );
        let expected: Vec<_> = events
            .into_iter()
            .flat_map(|(start, end)| start.into_iter().chain(end))
            .collect();
        let destroyed = destroyed.into_inner();
        assert_eq!(destroyed.len(), expected.len());
        for event in expected {
            assert_eq!(destroyed.iter().filter(|&&id| id == event).count(), 1);
        }
        launches
    }

    let launches = check(vec![
        (Some(10), Some(11)),
        (Some(12), Some(13)),
        (Some(14), Some(15)),
        (None, Some(17)),
        (Some(18), None),
    ]);
    assert_eq!(launches.len(), 5);
    assert_eq!(launches[0].as_ref().unwrap().start_us, 0);
    assert_eq!(launches[1].as_ref().unwrap().start_us, 2);
    assert_eq!(launches[2].as_ref().unwrap().gpu_ns, 1_000);
    assert!(launches[3].is_none());
    assert!(launches[4].is_none());

    let single = check(vec![(Some(20), Some(21))]);
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].as_ref().unwrap().start_us, 0);
}

#[test]
fn blocking_wait_ns_tracks_sync_waits() {
    let mut counters = DriverCounters::default();
    let result = SystemAmdDriver::measure_blocking_wait(&mut counters, || {
        std::thread::sleep(Duration::from_millis(2));
        17
    });
    assert_eq!(result, 17);
    let first_wait_ns = counters.blocking_wait_ns;
    assert!(first_wait_ns > 0, "host wait time should be recorded");

    SystemAmdDriver::measure_blocking_wait(&mut counters, || {
        std::thread::sleep(Duration::from_millis(2));
    });
    assert!(
        counters.blocking_wait_ns > first_wait_ns,
        "repeated blocking calls should accumulate host time"
    );
}

#[test]
fn asynchronous_kernel_faults_poison_the_context() {
    for result in [
        HIP_ERROR_ILLEGAL_ADDRESS,
        HIP_ERROR_LAUNCH_TIMEOUT,
        HIP_ERROR_ASSERT,
        HIP_ERROR_LAUNCH_FAILURE,
        HIP_ERROR_PRIOR_LAUNCH_FAILURE,
        HIP_ERROR_CONTEXT_IS_DESTROYED,
        HIP_ERROR_UNKNOWN,
    ] {
        assert_eq!(
            classify_result(result),
            AmdErrorClass::ContextLost,
            "hipError_t {result} leaves the context unusable"
        );
    }
}

#[test]
fn launch_configuration_and_image_failures_leave_the_context_intact() {
    for result in [
        HIP_ERROR_INVALID_VALUE,
        HIP_ERROR_INVALID_CONFIGURATION,
        HIP_ERROR_INVALID_DEVICE_FUNCTION,
        HIP_ERROR_INVALID_IMAGE,
        HIP_ERROR_NO_BINARY_FOR_GPU,
        HIP_ERROR_INVALID_KERNEL_FILE,
        HIP_ERROR_INVALID_SOURCE,
        HIP_ERROR_NOT_FOUND,
        HIP_ERROR_LAUNCH_OUT_OF_RESOURCES,
    ] {
        assert_eq!(
            classify_result(result),
            AmdErrorClass::Rejected,
            "hipError_t {result} is a refusal, not a fault"
        );
    }
}

#[test]
fn memory_support_and_availability_results_have_their_own_classes() {
    assert_eq!(
        classify_result(HIP_ERROR_OUT_OF_MEMORY),
        AmdErrorClass::OutOfMemory
    );
    assert_eq!(
        classify_result(HIP_ERROR_NOT_SUPPORTED),
        AmdErrorClass::Unsupported
    );
    for result in [
        HIP_ERROR_NOT_INITIALIZED,
        HIP_ERROR_NO_DEVICE,
        HIP_ERROR_INVALID_DEVICE,
        HIP_ERROR_INSUFFICIENT_DRIVER,
        HIP_ERROR_OPERATING_SYSTEM,
    ] {
        assert_eq!(classify_result(result), AmdErrorClass::Unavailable);
    }
}

#[test]
fn an_unlisted_result_is_a_driver_failure_not_a_recoverable_one() {
    assert_eq!(classify_result(12_345), AmdErrorClass::Driver);
}

#[test]
fn uuids_print_in_the_canonical_spelling() {
    let bytes = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd,
        0xef,
    ];
    assert_eq!(format_uuid(&bytes), "01234567-89ab-cdef-0123-456789abcdef");
}

/// A `hipDeviceProp_tR0600` block for an MI300-class device, written field by
/// field at the offsets the binding reads, with `gcnArchName` far from the
/// front as in the real structure.
pub(super) fn properties_block(arch: &str, warp_size: u32, major: u32) -> Vec<u8> {
    let mut block = vec![0_u8; PROPERTIES_BYTES];
    let name = b"AMD Instinct MI300X";
    block[..name.len()].copy_from_slice(name);
    let put32 = |block: &mut Vec<u8>, at: usize, value: u32| {
        block[at..at + 4].copy_from_slice(&value.to_ne_bytes());
    };
    block[props::TOTAL_GLOBAL_MEM..props::TOTAL_GLOBAL_MEM + 8]
        .copy_from_slice(&(192_u64 << 30).to_ne_bytes());
    block[props::SHARED_MEM_PER_BLOCK..props::SHARED_MEM_PER_BLOCK + 8]
        .copy_from_slice(&65_536_u64.to_ne_bytes());
    put32(&mut block, props::WARP_SIZE, warp_size);
    put32(&mut block, props::MAX_THREADS_PER_BLOCK, 1024);
    put32(&mut block, props::MAJOR, major);
    put32(&mut block, props::MULTI_PROCESSOR_COUNT, 304);
    put32(&mut block, props::INTEGRATED, 0);
    let at = 1264;
    block[at..at + arch.len()].copy_from_slice(arch.as_bytes());
    block
}

#[test]
fn a_cdna_device_reports_a_64_lane_wavefront_and_its_architecture() {
    let parsed = parse_properties(&properties_block("gfx942", 64, 9)).unwrap();
    assert_eq!(parsed.name, "AMD Instinct MI300X");
    assert_eq!(parsed.gcn_arch, "gfx942");
    assert_eq!(parsed.warp_size, 64);
    assert_eq!(parsed.compute_units, 304);
    assert_eq!(parsed.max_threads_per_block, 1024);
    assert_eq!(parsed.shared_memory_bytes, 65_536);
    assert_eq!(parsed.total_bytes, 192 << 30);
    assert!(!parsed.integrated);
}

#[test]
fn an_rdna_device_reports_a_32_lane_wavefront_and_feature_flags_survive() {
    let parsed = parse_properties(&properties_block("gfx1100", 32, 11)).unwrap();
    assert_eq!(parsed.warp_size, 32);
    let parsed = parse_properties(&properties_block("gfx90a:sramecc+:xnack-", 64, 9)).unwrap();
    assert_eq!(parsed.gcn_arch, "gfx90a:sramecc+:xnack-");
}

#[test]
fn a_property_block_that_does_not_fit_the_layout_is_refused_not_described() {
    // A wavefront that is neither 32 nor 64 lanes: wrong layout, not a device.
    assert!(parse_properties(&properties_block("gfx942", 48, 9)).is_err());
    // `major` that disagrees with the architecture name.
    assert!(parse_properties(&properties_block("gfx942", 64, 11)).is_err());
    // No architecture name at all.
    let mut block = properties_block("gfx942", 64, 9);
    block[1264..1270].fill(0);
    let error = parse_properties(&block).err().unwrap();
    assert!(error.contains("gfx architecture"), "{error}");
    // A truncated block.
    assert!(parse_properties(&[0_u8; 100]).is_err());
}

#[test]
fn event_elapsed_time_converts_milliseconds_exactly_and_refuses_values_the_conversion_cannot_carry()
{
    // Fractional milliseconds survive: 1.5 ms is 1_500_000 ns, preserving the
    // fractional microseconds the event timer reports.
    assert_eq!(event_ms_to_ns(1.5), Some(1_500_000));
    assert_eq!(event_ms_to_ns(0.25), Some(250_000));
    assert_eq!(event_ms_to_ns(0.0), Some(0));
    assert_eq!(event_ms_to_ns(1.0e9), Some(1_000_000_000_000_000));
    // A negative reading is a failed measurement, not a duration.
    assert_eq!(event_ms_to_ns(-0.25), None);
    // NaN and infinity are not durations either.
    assert_eq!(event_ms_to_ns(f32::NAN), None);
    assert_eq!(event_ms_to_ns(f32::INFINITY), None);
    // A span past what u64 nanoseconds carry gives None; the saturating
    // `as` cast this conversion replaced returned u64::MAX here.
    assert_eq!(event_ms_to_ns(1.0e30), None);
}

#[test]
fn system_device_addresses_and_event_tokens_convert_without_pedantic_suppressions() {
    // Every address fits a 64-bit host's usize exactly, so the pointer
    // round-trips with nothing lost — and carries, without an allow.
    let pointer = device_ptr(0x1234);
    assert_eq!(pointer as usize, 0x1234);
    assert_eq!(event_from_token(0x1234), pointer);
    // (A host wider than usize would fail the conversion to a null pointer
    // for the runtime to refuse; HIP targets only 64-bit hosts, so that
    // branch has no host to run on here.)
    // The cast suppressions stay gone: a new cast brings back no allow.
    assert!(
        !include_str!("system.rs").contains("allow(clippy::cast_"),
        "system.rs must carry its casts, not suppress the pedantic lints"
    );
}
