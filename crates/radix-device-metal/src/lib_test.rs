use super::{
    msl_kernel_entry_names, require_allocation, require_contents, FakeMetalDriver, MetalDriver,
    E_METAL_DRIVER, E_METAL_OUT_OF_MEMORY,
};

#[test]
fn injected_buffer_allocation_failure_returns_metal_out_of_memory() {
    let error = require_allocation((), true).unwrap_err();
    assert_eq!(error.code, E_METAL_OUT_OF_MEMORY);
}

/// A failed allocation is a nil object whose drop aborts the process, so
/// `require_allocation` must report the failure without dropping it.
#[test]
fn a_failed_allocation_is_not_dropped() {
    struct AbortsOnDrop;
    impl Drop for AbortsOnDrop {
        fn drop(&mut self) {
            panic!("a failed allocation was dropped");
        }
    }
    let error = require_allocation(AbortsOnDrop, true)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(error.code, E_METAL_OUT_OF_MEMORY);
}

#[test]
fn injected_null_contents_returns_metal_out_of_memory() {
    let error = require_contents(std::ptr::null_mut::<u8>()).unwrap_err();
    assert_eq!(error.code, E_METAL_OUT_OF_MEMORY);
}

#[test]
fn fake_load_module_reports_non_utf8_and_missing_entry() {
    let mut driver = FakeMetalDriver::default();
    assert_eq!(
        driver.load_module(&[0xff, 0xfe]).unwrap_err().code,
        E_METAL_DRIVER
    );
    assert_eq!(
        driver.load_module(b"kernel void").unwrap_err().code,
        E_METAL_DRIVER
    );
    assert!(driver.load_module(b"kernel void run() {}").is_ok());
}

#[test]
fn msl_entry_scan_ignores_comments_and_matches_keyword_tokens() {
    let source = "// kernel void line_comment() {}\n/* kernel void block_comment() {} */\nkernel /* qualifier comment */\n void actual() {}";
    assert_eq!(msl_kernel_entry_names(source).unwrap(), ["actual"]);
}

/// Retired storage reclaims only behind a terminal fence: a command buffer
/// that completed or failed no longer names anything its encoders bound,
/// while every earlier status can still be executing.
#[cfg(target_os = "macos")]
#[test]
fn retired_reclamation_requires_a_terminal_fence_status() {
    use metal::MTLCommandBufferStatus as Status;
    assert!(!super::command_buffer_status_is_terminal(
        Status::NotEnqueued
    ));
    assert!(!super::command_buffer_status_is_terminal(Status::Enqueued));
    assert!(!super::command_buffer_status_is_terminal(Status::Committed));
    assert!(!super::command_buffer_status_is_terminal(Status::Scheduled));
    assert!(super::command_buffer_status_is_terminal(Status::Completed));
    assert!(super::command_buffer_status_is_terminal(Status::Error));
}

#[test]
fn untimed_window_launches_reduces_commits_while_preserving_overlap() {
    use super::window_machine::{
        CommitOutcome, SamplingPoint, SealedWindow, SettledBatch, WindowConfig, WindowMachine,
        WindowOps,
    };
    use super::{GPU_SAMPLE_LAUNCH_CAPACITY, UNTIMED_WINDOW_LAUNCHES};

    const { assert!(UNTIMED_WINDOW_LAUNCHES >= 256) };
    const { assert!(UNTIMED_WINDOW_LAUNCHES <= GPU_SAMPLE_LAUNCH_CAPACITY) };

    struct CountingOps {
        commits: u64,
        ended_encoders: u64,
        allocated_stores: u64,
    }
    impl WindowOps<(), (), ()> for CountingOps {
        fn probe_sampling(&mut self) -> Option<(SamplingPoint, ())> {
            self.allocated_stores += 1;
            Some((SamplingPoint::StageBoundary, ()))
        }
        fn alloc_sample_store(&mut self) -> Option<()> {
            self.allocated_stores += 1;
            Some(())
        }
        fn new_command_buffer(&mut self) {}
        fn new_serial_encoder(&mut self, _command_buffer: &()) {}
        fn end_encoder(&mut self, _encoder: ()) {
            self.ended_encoders += 1;
        }
        fn commit_command_buffer(&mut self, _command_buffer: &()) {
            self.commits += 1;
        }
        fn wait_and_resolve(
            &mut self,
            windows: Vec<SealedWindow<(), ()>>,
            _point: Option<SamplingPoint>,
            _is_full_settle: bool,
        ) -> SettledBatch<()> {
            SettledBatch {
                completed_ok: true,
                points: Vec::new(),
                returned_stores: Vec::new(),
                window_count: windows.len() as u64,
            }
        }
    }

    let mut ops = CountingOps {
        commits: 0,
        ended_encoders: 0,
        allocated_stores: 0,
    };
    let mut machine = WindowMachine::new(WindowConfig {
        timed_window_cap: GPU_SAMPLE_LAUNCH_CAPACITY,
        untimed_window_cap: UNTIMED_WINDOW_LAUNCHES,
        max_in_flight: 16,
    });
    // 571 launches models a 28-layer token decode step.
    const TOKEN_LAUNCHES: u64 = 571;
    for _ in 0..TOKEN_LAUNCHES {
        let _window = machine.prepare_launch(&mut ops);
        machine.record_launch_encoded();
    }
    let expected_mid_step_commits = (TOKEN_LAUNCHES - 1) / UNTIMED_WINDOW_LAUNCHES;
    assert_eq!(machine.in_flight_len() as u64, expected_mid_step_commits);
    assert_eq!(ops.commits, expected_mid_step_commits);
    assert!(
        expected_mid_step_commits >= 1,
        "deep model step must still commit mid-step for GPU overlap"
    );
    let outcome = machine.commit_step(&mut ops);
    assert_eq!(
        outcome,
        CommitOutcome::Committed {
            submits: expected_mid_step_commits + 1,
        }
    );
    assert_eq!(ops.allocated_stores, 0);
}
