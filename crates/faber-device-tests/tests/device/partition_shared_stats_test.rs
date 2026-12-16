//! U8's real-Metal resource regression: shared partitions add neither
//! command submissions nor blocking waits, and do not allocate per-share
//! device scratch. The budget twin proves one shared pool admits a buffer
//! larger than any one private partition's share.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::{MetalSpan, system_device_registry_spanning};
use faber_device_runtime::radix_device_core::backend::{DeviceBackend, DeviceClass};
use faber_device_runtime::radix_device_core::error::E_DEVICE_OUT_OF_MEMORY;
use faber_device_runtime::radix_device_core::policy::BudgetRequest;
use faber_device_runtime::radix_device_core::registry::{
    DeviceRegistry, DeviceSelection as RegistrySelection,
};
use faber_device_runtime::radix_device_core::runtime::RuntimeStats;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

/// Shared mode rewrites each share's lane-range argument inline. It adds no
/// device allocation: scan prefixes/partials and scalar slots are allocated
/// once by the dispatcher before the runtime splits a launch. `peak_allocated_bytes`
/// records device-buffer bytes, so the partition-specific scratch allowance
/// is exactly zero, not a measurement tolerance.
const SHARED_PARTITION_DEVICE_SCRATCH_BOUND_BYTES: u64 = 0;

/// A small, explicitly declared plain-Metal budget; keeping the allocation
/// under eight MiB exercises the partition-share rule without a large probe.
const BUDGET_BYTES: u64 = 8 * 1024 * 1024;
const NEAR_LIMIT_BUFFER_BYTES: u64 = BUDGET_BYTES - 64 * 1024;
const PARTITION_COUNT: u32 = 8;

fn a2_stencil_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/a2-flood-stencil")
}

fn scan_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-scan-device")
}

fn metal_is_available() -> bool {
    let Some(info) = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
    else {
        return false;
    };
    faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id).is_ok()
}

fn run_metal(
    package: &Path,
    metal_span: MetalSpan,
    partitions: u32,
) -> (Vec<String>, RuntimeStats) {
    let target = match metal_span {
        MetalSpan::Unspanned => ClifTestTarget::Metal,
        MetalSpan::Shared => ClifTestTarget::MetalSpan,
        MetalSpan::PrivateCopies => ClifTestTarget::MetalPrivateCopies,
    };
    let mut req = request(package, target, &[]);
    req.partitions = Some(partitions);
    let run = run_package(req);
    assert_eq!(
        run.exit_status,
        0,
        "Metal/{partitions} failed for {}: {}",
        package.display(),
        run.stderr
    );
    let stats = run
        .runtime_receipt
        .as_ref()
        .expect("Metal run emitted runtime receipt")
        .to_runtime_stats();
    (run.stdout_lines, stats)
}

fn assert_same_host_syncs(plain: &RuntimeStats, shared: &RuntimeStats, route: &str) {
    assert_eq!(
        shared.blocking_wait_count, plain.blocking_wait_count,
        "{route}: shared partitions must not add blocking waits; plain={plain:?}, shared={shared:?}"
    );
    // An untimed window is committed every `UNTIMED_WINDOW_LAUNCHES` launches so
    // the GPU starts while the host encodes. Split launches fill more windows;
    // beyond those, partitions must not add command-buffer submissions.
    let filled_windows =
        shared.gpu_launch_count / faber_device_runtime::radix_device_metal::UNTIMED_WINDOW_LAUNCHES;
    assert!(
        shared.command_submit_count <= shared.blocking_wait_count + filled_windows,
        "{route}: shared partitions must not add command-buffer submissions beyond the windows their launches fill; plain={plain:?}, shared={shared:?}"
    );
    assert!(
        shared
            .peak_allocated_bytes
            .abs_diff(plain.peak_allocated_bytes)
            <= SHARED_PARTITION_DEVICE_SCRATCH_BOUND_BYTES,
        "{route}: partition-specific device scratch exceeded the derived {}-byte bound; plain={plain:?}, shared={shared:?}",
        SHARED_PARTITION_DEVICE_SCRATCH_BOUND_BYTES
    );
}

fn open_metal_session(
    metal_span: MetalSpan,
    partitions: u32,
) -> faber_device_runtime::radix_device_core::error::HostResult<DeviceSession> {
    let mut registry: DeviceRegistry = system_device_registry_spanning(metal_span, 1);
    let opened = registry.open_partitioned(
        RegistrySelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
        BudgetRequest::Declared(BUDGET_BYTES),
        None,
        NonZeroU32::new(partitions).expect("positive partition count"),
    )?;
    DeviceSession::from_opened(opened)
}

fn assert_fixture_matches_plain_metal(package: &Path, name: &str, partitions: u32) {
    let (plain_output, plain_stats) = run_metal(package, MetalSpan::Unspanned, 1);
    let (shared_output, shared_stats) = run_metal(package, MetalSpan::Shared, partitions);
    assert_eq!(
        shared_output, plain_output,
        "{name}: Metal/{partitions} output must match plain Metal"
    );
    assert_same_host_syncs(
        &plain_stats,
        &shared_stats,
        &format!("{name}/Shared/{partitions}"),
    );
}

fn require_metal() {
    assert!(
        metal_is_available(),
        "Metal hardware is required for U8; these tests must not certify without it"
    );
}

/// Red proof with the temporary shared per-share `sync` in `span.rs` active:
/// run each of these commands separately; each must fail first on its own
/// blocking-wait assertion:
/// `cargo test -p faber --lib shared_a2_stencil_p3_stats_match_plain_metal`
/// `cargo test -p faber --lib shared_a2_stencil_p8_stats_match_plain_metal`
/// `cargo test -p faber --lib shared_scan_p3_stats_match_plain_metal`
/// `cargo test -p faber --lib shared_scan_p8_stats_match_plain_metal`
#[test]
fn shared_a2_stencil_p3_stats_match_plain_metal() {
    require_metal();
    assert_fixture_matches_plain_metal(&a2_stencil_package(), "A2-stencil", 3);
}

#[test]
fn shared_a2_stencil_p8_stats_match_plain_metal() {
    require_metal();
    assert_fixture_matches_plain_metal(&a2_stencil_package(), "A2-stencil", 8);
}

#[test]
fn shared_scan_p3_stats_match_plain_metal() {
    require_metal();
    assert_fixture_matches_plain_metal(&scan_package(), "scan", 3);
}

#[test]
fn shared_scan_p8_stats_match_plain_metal() {
    require_metal();
    assert_fixture_matches_plain_metal(&scan_package(), "scan", 8);
}

#[test]
fn shared_eight_partitions_admit_near_plain_limit_buffer_private_copies_refuse_it() {
    require_metal();

    let mut plain = open_metal_session(MetalSpan::Unspanned, 1)
        .unwrap_or_else(|error| panic!("plain Metal admission failed: {error:?}"));
    plain
        .alloc(NEAR_LIMIT_BUFFER_BYTES)
        .unwrap_or_else(|error| panic!("plain Metal refused near-limit buffer: {error:?}"));

    let mut shared = open_metal_session(MetalSpan::Shared, PARTITION_COUNT)
        .unwrap_or_else(|error| panic!("shared Metal admission failed: {error:?}"));
    shared
        .alloc(NEAR_LIMIT_BUFFER_BYTES)
        .unwrap_or_else(|error| panic!("shared Metal refused near-limit buffer: {error:?}"));

    let mut private = open_metal_session(MetalSpan::PrivateCopies, PARTITION_COUNT)
        .unwrap_or_else(|error| panic!("private-copy Metal admission failed: {error:?}"));
    let error = private
        .alloc(NEAR_LIMIT_BUFFER_BYTES)
        .expect_err("private copies must enforce each partition's one-MiB share");
    assert_eq!(error.code, E_DEVICE_OUT_OF_MEMORY, "{error:?}");
    assert!(
        error.has_arg("requested_bytes", &NEAR_LIMIT_BUFFER_BYTES.to_string()),
        "the refusal must identify the requested allocation: {error:?}"
    );
    assert!(
        error.has_arg(
            "budget_bytes",
            &(BUDGET_BYTES / u64::from(PARTITION_COUNT)).to_string()
        ),
        "the refusal must identify one private partition's budget: {error:?}"
    );
}
