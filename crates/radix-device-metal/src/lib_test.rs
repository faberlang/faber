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
