use super::*;
use std::time::Duration;

#[test]
fn system_test_launch_event_resolution_keeps_origin_alive_and_destroys_each_event_once() {
    fn check(events: Vec<(Option<i32>, Option<i32>)>) -> Vec<Option<GpuLaunchTiming>> {
        let destroyed = std::cell::RefCell::new(Vec::new());
        let (launches, retained) = SystemCudaDriver::resolve_launch_events(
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
            false,
        );
        assert_eq!(retained, None);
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
    let result = SystemCudaDriver::measure_blocking_wait(&mut counters, || {
        std::thread::sleep(Duration::from_millis(2));
        17
    });
    assert_eq!(result, 17);
    let first_wait_ns = counters.blocking_wait_ns;
    assert!(first_wait_ns > 0, "host wait time should be recorded");

    SystemCudaDriver::measure_blocking_wait(&mut counters, || {
        std::thread::sleep(Duration::from_millis(2));
    });
    assert!(
        counters.blocking_wait_ns > first_wait_ns,
        "repeated blocking calls should accumulate host time"
    );
}

#[test]
fn asynchronous_kernel_faults_poison_the_context() {
    for result in [700, 702, 710, 714, 715, 716, 717, 718, 719, 999] {
        assert_eq!(
            classify_result(result),
            CudaErrorClass::ContextLost,
            "CUresult {result} destroys the context and every buffer in it"
        );
    }
}

#[test]
fn launch_configuration_and_image_failures_leave_the_context_intact() {
    for result in [1, 200, 209, 218, 222, 300, 500, 701] {
        assert_eq!(
            classify_result(result),
            CudaErrorClass::Rejected,
            "CUresult {result} is a refusal, not a fault"
        );
    }
}

#[test]
fn memory_and_availability_results_have_their_own_classes() {
    assert_eq!(classify_result(2), CudaErrorClass::OutOfMemory);
    for result in [3, 100, 101, 304, 803] {
        assert_eq!(classify_result(result), CudaErrorClass::Unavailable);
    }
}

#[test]
fn an_unlisted_result_is_a_driver_failure_not_a_recoverable_one() {
    assert_eq!(classify_result(12_345), CudaErrorClass::Driver);
}

#[test]
fn uuids_print_in_the_nvidia_smi_spelling() {
    let bytes = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd,
        0xef,
    ];
    assert_eq!(format_uuid(&bytes), "01234567-89ab-cdef-0123-456789abcdef");
}

#[test]
fn system_test_launch_event_resolution_retains_only_last_end() {
    let destroyed = std::cell::RefCell::new(Vec::new());
    let (timings, retained) = SystemCudaDriver::resolve_launch_events(
        vec![(Some(10), Some(11)), (Some(12), Some(13))],
        |start, end| {
            assert!(!destroyed.borrow().contains(&start));
            assert!(!destroyed.borrow().contains(&end));
            Some(u64::try_from(end - start).unwrap() * 1_000)
        },
        |event| destroyed.borrow_mut().push(event),
        true,
    );
    assert_eq!(timings.len(), 2);
    assert_eq!(retained, Some(13));
    let mut destroyed = destroyed.into_inner();
    destroyed.sort_unstable();
    assert_eq!(destroyed, vec![10, 11, 12]);

    let (timings, retained) = SystemCudaDriver::resolve_launch_events(
        vec![(Some(20), None)],
        |_, _| Some(0),
        |_| {},
        true,
    );
    assert_eq!(timings, vec![None]);
    assert_eq!(retained, None);
}
