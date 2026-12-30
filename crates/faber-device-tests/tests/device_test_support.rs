//! Shared subprocess harness for running Faber packages on the CLIF JIT and
//! device-session routes inside `faber-device-tests`.
//!
//! Because `faber_rt_clif::run_program` and `run_device_image` own process
//! stdout/stderr and exit the process on completion or device fault, tests
//! drive execution through one dedicated child test entrypoint
//! (`clif_jit_test_child_runner`) parameterized via JSON in an environment
//! variable.

use faber_cli::device_cli::device_test_hooks::{
    self, DeviceJitTestOutcome, run_clif_jit_on_device_explicit,
    run_clif_jit_with_registry_explicit,
};
use faber_cli::device_cli::mir_session::CpuDeviceShape;
use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
use faber_device_runtime::radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};
use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase};
use radix::module::driver::Config;
use radix::program::mir::DeviceSelection;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

const CHILD_SPEC_ENV: &str = "FABER_CLIF_TEST_SPEC";
const RECEIPT_OUT_ENV: &str = "FABER_CLIF_TEST_RECEIPT_OUT";
const STDOUT_BEGIN_MARKER: &str = "FABER_CLIF_TEST_STDOUT_BEGIN";

/// Which CLIF JIT route the child runner executes.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[allow(dead_code)] // Variants are used selectively across platform-gated tests.
pub(crate) enum ClifTestTarget {
    /// Kernel-free host package (plain CLIF JIT or host tensor bridge).
    Host,
    /// CPU device session via CLIF JIT (`--device cpu`).
    Cpu,
    /// Physical Metal device session via CLIF JIT (`--device metal`).
    Metal,
    /// Physical CUDA device session via CLIF JIT (`--device cuda`).
    Cuda,
    /// Physical AMD device session via CLIF JIT (`--device amd`).
    Amd,
    /// Fake CUDA driver (`FakeCudaDriver`, sm_120) via CLIF JIT.
    FakeCuda,
    /// Fake AMD driver (`FakeAmdDriver`, gfx942) via CLIF JIT.
    FakeAmd,
    /// One named test case over a fake Metal session via the one-case executor.
    FakeMetalCase,
    /// One named test case over a registry with no Metal runtime (explicit refusal).
    MissingMetalCase,
    /// Private-copies spanning CUDA runtime over the lowest-ordinal physical GPU.
    CudaPrivateCopies { host_staged: bool },
    /// Spanning Metal runtime (`MetalSpan::Shared`) over physical Metal devices.
    #[cfg(target_os = "macos")]
    MetalSpan,
    /// Spanning Metal runtime (`MetalSpan::PrivateCopies`) over physical Metal devices.
    #[cfg(target_os = "macos")]
    MetalPrivateCopies,
}

/// Optional fold-policy override applied inside the child process before building device images.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum ClifFoldOverride {
    PointwiseOff,
    TransposeOff,
}

/// Serializable request passed from a parent test to the child runner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ClifTestRequest {
    pub(crate) input: PathBuf,
    pub(crate) target: ClifTestTarget,
    pub(crate) args: Vec<String>,
    pub(crate) library_home: Option<PathBuf>,
    pub(crate) host_kernels: bool,
    pub(crate) cpu_workers: Option<u32>,
    pub(crate) cpu_lane_split_min_chunk_ns: Option<u64>,
    pub(crate) partitions: Option<u32>,
    pub(crate) deterministic: bool,
    pub(crate) providers_none: bool,
    pub(crate) no_fuse: bool,
    pub(crate) safe_kernels: bool,
    pub(crate) fold_override: Option<ClifFoldOverride>,
    pub(crate) case_name: Option<String>,
    pub(crate) diagnostics_out: Option<PathBuf>,
}

/// Serializable subset of `SpanStats` captured from the child runner.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct ClifSpanStats {
    pub(crate) partitions: u64,
    pub(crate) moved_bytes: u64,
    pub(crate) transfers: u64,
    pub(crate) replica_write_bytes: u64,
    pub(crate) split_launches: u64,
    pub(crate) replicated_launches: u64,
    pub(crate) first_launches: u64,
    pub(crate) peer_bytes: u64,
    pub(crate) cluster_peer_bytes: u64,
    pub(crate) host_staged_bytes: u64,
    pub(crate) link_count: usize,
    pub(crate) link_classes: Vec<String>,
    pub(crate) host_wait_all_count: u64,
    pub(crate) peer_copies: u64,
    pub(crate) peer_copy_bytes: u64,
    pub(crate) host_scatters: u64,
    pub(crate) host_gathers: u64,
    pub(crate) entries: Vec<(u64, Option<String>)>,
}

/// Serializable snapshot of `DispatcherReceipt` captured right before `device_finish` tears down.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct ClifRuntimeReceipt {
    pub(crate) command_submit_count: u64,
    pub(crate) blocking_wait_count: u64,
    pub(crate) cpu_launch_count: u64,
    pub(crate) gpu_launch_count: u64,
    pub(crate) launch_count: u64,
    pub(crate) blocking_wait_ns: u64,
    pub(crate) gpu_busy_ns: u64,
    pub(crate) live_modules: u64,
    pub(crate) live_buffers: u64,
    pub(crate) allocated_bytes: u64,
    pub(crate) peak_allocated_bytes: u64,
    pub(crate) buffer_alloc_count: u64,
    pub(crate) buffer_release_count: u64,
    pub(crate) buffer_pool_hits: u64,
    pub(crate) buffer_pool_buffers: u64,
    pub(crate) buffer_pool_bytes: u64,
    pub(crate) host_to_device_bytes: u64,
    pub(crate) device_to_host_bytes: u64,
    pub(crate) timed_launch_count: u64,
    pub(crate) untimed_launch_count: u64,
    pub(crate) uploads: u64,
    pub(crate) uploaded_bytes: u64,
    pub(crate) downloads: u64,
    pub(crate) downloaded_bytes: u64,
    pub(crate) downloaded_elements: u64,
    pub(crate) typed_uploads: u64,
    pub(crate) typed_downloads: u64,
    pub(crate) span: Option<ClifSpanStats>,
    pub(crate) span_avoidable: Vec<(String, String, Option<String>)>,
    pub(crate) launch_log_entries: Vec<String>,
    pub(crate) kir_launches: Vec<(String, String, String, u64)>,
    pub(crate) kir_not_yet_count: usize,
    pub(crate) host_fresh_output_bytes: u64,
    pub(crate) cpu_workers_observed: u64,
    pub(crate) cpu_partitions_observed: u64,
    pub(crate) cpu_logical_calls: u64,
    pub(crate) cpu_stage_launches: u64,
    pub(crate) cpu_started_chunks: u64,
    pub(crate) cpu_completed_chunks: u64,
    pub(crate) cpu_native_evaluations: u64,
    pub(crate) cpu_evaluator_invocations: u64,
    pub(crate) cpu_launches: Vec<(String, u64, bool)>,
    pub(crate) kir_chunk_striped_calls: usize,
    pub(crate) kir_chunk_stride4_calls: usize,
    pub(crate) kir_chunk_direct_calls: usize,
    pub(crate) fold_override_takes: u32,
}

impl ClifRuntimeReceipt {
    pub(crate) fn from_dispatcher(
        receipt: &faber_device_runtime::device::DispatcherReceipt,
    ) -> Self {
        let rt = &receipt.runtime;
        Self {
            command_submit_count: rt.command_submit_count,
            blocking_wait_count: rt.blocking_wait_count,
            cpu_launch_count: rt.cpu_launch_count,
            gpu_launch_count: rt.gpu_launch_count,
            launch_count: rt.launch_count,
            blocking_wait_ns: rt.blocking_wait_ns,
            gpu_busy_ns: rt.gpu_busy_ns,
            live_modules: rt.live_modules,
            live_buffers: rt.live_buffers,
            allocated_bytes: rt.allocated_bytes,
            peak_allocated_bytes: rt.peak_allocated_bytes,
            buffer_alloc_count: rt.buffer_alloc_count,
            buffer_release_count: rt.buffer_release_count,
            buffer_pool_hits: rt.buffer_pool_hits,
            buffer_pool_buffers: rt.buffer_pool_buffers,
            buffer_pool_bytes: rt.buffer_pool_bytes,
            host_to_device_bytes: rt.host_to_device_bytes,
            device_to_host_bytes: rt.device_to_host_bytes,
            timed_launch_count: rt.timed_launch_count,
            untimed_launch_count: rt.untimed_launch_count,
            uploads: receipt.transfers.uploads,
            uploaded_bytes: receipt.transfers.uploaded_bytes,
            downloads: receipt.transfers.downloads,
            downloaded_bytes: receipt.transfers.downloaded_bytes,
            downloaded_elements: receipt.transfers.downloaded_elements,
            typed_uploads: receipt.transfers.typed_uploads,
            typed_downloads: receipt.transfers.typed_downloads,
            span: rt.span.as_ref().map(|span| ClifSpanStats {
                partitions: span.partitions,
                moved_bytes: span.moved_bytes,
                transfers: span.transfers,
                replica_write_bytes: span.replica_write_bytes,
                split_launches: span.split_launches,
                replicated_launches: span.replicated_launches,
                first_launches: span.first_launches,
                peer_bytes: span.peer_bytes,
                cluster_peer_bytes: span.cluster_peer_bytes,
                host_staged_bytes: span.host_staged_bytes,
                link_count: span.links.len(),
                link_classes: span
                    .links
                    .iter()
                    .map(|l| l.class.as_str().to_owned())
                    .collect(),
                host_wait_all_count: span
                    .syncs
                    .iter()
                    .find(|r| {
                        r.kind
                            == faber_device_runtime::radix_device_core::runtime::SpanSyncKind::HostWaitAll
                    })
                    .map_or(0, |r| r.count),
                peer_copies: span.peer.copies,
                peer_copy_bytes: span.peer.bytes,
                host_scatters: span.host_scatters,
                host_gathers: span.host_gathers,
                entries: span
                    .entries
                    .iter()
                    .map(|e| (e.first_launches, e.fallback.map(|f| format!("{f:?}"))))
                    .collect(),
            }),
            span_avoidable: receipt
                .span_avoidable
                .iter()
                .map(|(_, class)| {
                    (
                        class.kind().as_str().to_owned(),
                        class.name().to_owned(),
                        Some(class.detail()),
                    )
                })
                .collect(),
            launch_log_entries: receipt
                .launch_log
                .iter()
                .map(|(entry, _)| entry.clone())
                .collect(),
            kir_launches: receipt.kir_launches.clone(),
            kir_not_yet_count: receipt.kir_not_yet.len(),
            host_fresh_output_bytes: receipt.host_fresh_output_bytes,
            cpu_workers_observed: rt.cpu_partitions.as_ref().map_or(0, |c| c.workers),
            cpu_partitions_observed: rt.cpu_partitions.as_ref().map_or(0, |c| c.partitions),
            cpu_logical_calls: rt
                .cpu_partitions
                .as_ref()
                .map_or(0, |c| c.work.logical_calls),
            cpu_stage_launches: rt
                .cpu_partitions
                .as_ref()
                .map_or(0, |c| c.work.stage_launches),
            cpu_started_chunks: rt
                .cpu_partitions
                .as_ref()
                .map_or(0, |c| c.work.started_chunks),
            cpu_completed_chunks: rt
                .cpu_partitions
                .as_ref()
                .map_or(0, |c| c.work.completed_chunks),
            cpu_native_evaluations: rt
                .cpu_partitions
                .as_ref()
                .map_or(0, |c| c.work.native_evaluations),
            cpu_evaluator_invocations: rt
                .cpu_partitions
                .as_ref()
                .map_or(0, |c| c.work.evaluator_invocations),
            cpu_launches: rt.cpu_partitions.as_ref().map_or_else(Vec::new, |c| {
                c.launches
                    .iter()
                    .map(|l| (l.entry.clone(), l.workgroups, l.complete))
                    .collect()
            }),
            kir_chunk_striped_calls: faber_device_runtime::device::cpu_engine::KIR_CHUNK_STRIPED_CALLS
                .load(std::sync::atomic::Ordering::Relaxed),
            kir_chunk_stride4_calls: faber_device_runtime::device::cpu_engine::KIR_CHUNK_STRIDE4_CALLS
                .load(std::sync::atomic::Ordering::Relaxed),
            kir_chunk_direct_calls: faber_device_runtime::device::cpu_engine::KIR_CHUNK_DIRECT_CALLS
                .load(std::sync::atomic::Ordering::Relaxed),
            fold_override_takes: faber_device_runtime::device::fold_override::takes(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn to_runtime_stats(
        &self,
    ) -> faber_device_runtime::radix_device_core::runtime::RuntimeStats {
        faber_device_runtime::radix_device_core::runtime::RuntimeStats {
            command_submit_count: self.command_submit_count,
            blocking_wait_count: self.blocking_wait_count,
            cpu_launch_count: self.cpu_launch_count,
            gpu_launch_count: self.gpu_launch_count,
            launch_count: self.launch_count,
            blocking_wait_ns: self.blocking_wait_ns,
            gpu_busy_ns: self.gpu_busy_ns,
            live_modules: self.live_modules,
            live_buffers: self.live_buffers,
            allocated_bytes: self.allocated_bytes,
            peak_allocated_bytes: self.peak_allocated_bytes,
            buffer_alloc_count: self.buffer_alloc_count,
            buffer_release_count: self.buffer_release_count,
            buffer_pool_hits: self.buffer_pool_hits,
            buffer_pool_buffers: self.buffer_pool_buffers,
            buffer_pool_bytes: self.buffer_pool_bytes,
            host_to_device_bytes: self.host_to_device_bytes,
            device_to_host_bytes: self.device_to_host_bytes,
            timed_launch_count: self.timed_launch_count,
            untimed_launch_count: self.untimed_launch_count,
            ..Default::default()
        }
    }
}

fn record_test_receipt(receipt: &faber_device_runtime::device::DispatcherReceipt) {
    let Ok(path) = std::env::var(RECEIPT_OUT_ENV) else {
        return;
    };
    let snapshot = ClifRuntimeReceipt::from_dispatcher(receipt);
    if let Ok(encoded) = serde_json::to_string(&snapshot) {
        let _ = std::fs::write(path, encoded);
    }
}

/// Serializable summary of a pre-execution compiler or admission diagnostic.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[allow(dead_code)] // Fields are inspected selectively across platform-gated tests.
pub(crate) struct ClifTestDiagnostic {
    pub(crate) code: Option<String>,
    pub(crate) diagnostic_id: Option<DiagnosticId>,
    pub(crate) phase: DiagnosticPhase,
    pub(crate) args: Vec<(String, String)>,
    pub(crate) rendered: String,
    pub(crate) debug: String,
}

impl ClifTestDiagnostic {
    fn from_diagnostic(diagnostic: &Diagnostic) -> Self {
        let rendered_args = diagnostic
            .args
            .iter()
            .map(|arg| format!("{arg:?}"))
            .collect::<Vec<_>>()
            .join(" ");
        Self {
            code: diagnostic.code.map(str::to_owned),
            diagnostic_id: diagnostic.diagnostic_id,
            phase: diagnostic.phase,
            args: diagnostic
                .args
                .iter()
                .map(|arg| (arg.name.to_owned(), arg.value.clone()))
                .collect(),
            rendered: format!("{rendered_args} {}", diagnostic.message),
            debug: format!("{diagnostic:?}"),
        }
    }
}

/// Captured outcome of one subprocess CLIF JIT package run.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)] // Fields are inspected selectively across platform-gated tests.
pub(crate) struct ClifTestRun {
    pub(crate) stdout_lines: Vec<String>,
    pub(crate) stderr: String,
    pub(crate) receipt: Option<String>,
    pub(crate) exit_status: i32,
    pub(crate) pre_exec_diagnostics: Vec<ClifTestDiagnostic>,
    pub(crate) runtime_receipt: Option<ClifRuntimeReceipt>,
}

impl ClifTestRun {
    /// Return `Ok(stdout_lines)` on exit status 0, or a human-readable error
    /// string combining pre-execution diagnostics and stderr on failure.
    #[allow(dead_code)]
    pub(crate) fn into_stdout_or_err(self) -> Result<Vec<String>, String> {
        if self.exit_status == 0 {
            return Ok(self.stdout_lines);
        }
        if !self.pre_exec_diagnostics.is_empty() {
            return Err(self
                .pre_exec_diagnostics
                .iter()
                .map(|diag| diag.rendered.clone())
                .collect::<Vec<_>>()
                .join("\n"));
        }
        Err(self.stderr)
    }

    /// Whether admission failed because this host lacks the requested device.
    #[allow(dead_code)]
    pub(crate) fn is_no_device(&self) -> bool {
        self.pre_exec_diagnostics.iter().any(|diag| {
            matches!(
                diag.diagnostic_id,
                Some(DiagnosticId::DeviceNoneAdmitted | DiagnosticId::DeviceUnavailable)
            )
        })
    }

    /// Return `Ok(stdout_lines)` on exit status 0, or rendered debug
    /// diagnostics / stderr lines on failure.
    #[allow(dead_code)]
    pub(crate) fn into_stdout_or_debug_lines(self) -> Result<Vec<String>, Vec<String>> {
        if self.exit_status == 0 {
            return Ok(self.stdout_lines);
        }
        if !self.pre_exec_diagnostics.is_empty() {
            return Err(self
                .pre_exec_diagnostics
                .into_iter()
                .map(|diag| diag.debug)
                .collect());
        }
        Err(self.stderr.lines().map(str::to_owned).collect())
    }
}

/// Execute `request` in a child test process and capture stdout, stderr,
/// device receipt, exit status, and any pre-execution diagnostics.
pub(crate) fn run_package(mut request: ClifTestRequest) -> ClifTestRun {
    let diag_dir = tempfile::tempdir().expect("create CLIF test diagnostic dir");
    let diag_path = diag_dir.path().join("diagnostics.json");
    let receipt_path = diag_dir.path().join("receipt.json");
    request.diagnostics_out = Some(diag_path.clone());
    let encoded = serde_json::to_string(&request).expect("encode CLIF test request");

    let child_test = format!(
        "{}::clif_jit_test_child_runner",
        module_path!()
            .split_once("::")
            .expect("crate prefix in module_path")
            .1
    );
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", &child_test, "--nocapture"])
        .env(CHILD_SPEC_ENV, encoded)
        .env(RECEIPT_OUT_ENV, &receipt_path)
        .output()
        .expect("spawn CLIF JIT child test runner");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let program_stdout = stdout
        .split_once(&format!("{STDOUT_BEGIN_MARKER}\n"))
        .map_or("", |(_, tail)| tail);
    let stdout_lines = program_stdout.lines().map(str::to_owned).collect();
    let receipt = stderr
        .lines()
        .find(|line| line.starts_with("device: selected backend "))
        .map(str::to_owned);
    let pre_exec_diagnostics = std::fs::read_to_string(&diag_path)
        .ok()
        .and_then(|json| serde_json::from_str::<Vec<ClifTestDiagnostic>>(&json).ok())
        .unwrap_or_default();
    let runtime_receipt = std::fs::read_to_string(&receipt_path)
        .ok()
        .and_then(|json| serde_json::from_str::<ClifRuntimeReceipt>(&json).ok());

    ClifTestRun {
        stdout_lines,
        stderr,
        receipt,
        exit_status: output.status.code().unwrap_or(-1),
        pre_exec_diagnostics,
        runtime_receipt,
    }
}

/// Convenience builder for a [`ClifTestRequest`].
pub(crate) fn request(input: &Path, target: ClifTestTarget, args: &[&str]) -> ClifTestRequest {
    ClifTestRequest {
        input: input.to_path_buf(),
        target,
        args: args.iter().map(|arg| (*arg).to_owned()).collect(),
        library_home: None,
        host_kernels: false,
        cpu_workers: None,
        cpu_lane_split_min_chunk_ns: None,
        partitions: None,
        deterministic: false,
        providers_none: false,
        no_fuse: false,
        safe_kernels: false,
        fold_override: None,
        case_name: None,
        diagnostics_out: None,
    }
}

/// Run `input` on the CPU device session as a reference oracle, asserting exit status 0.
#[allow(dead_code)]
pub(crate) fn run_cpu_oracle(input: &Path, args: &[&str]) -> Vec<String> {
    let run = run_package(request(input, ClifTestTarget::Cpu, args));
    run.into_stdout_or_err()
        .unwrap_or_else(|err| panic!("CPU oracle failed for {}: {err}", input.display()))
}

/// One fake CUDA device of compute capability 12.0 (KIR's CUDA target needs
/// 8.0 or newer), matching `class_bundle_hw_test`.
fn fake_cuda_registry() -> DeviceRegistry {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
        vec![CudaDeviceInfo {
            ordinal: 0,
            name: "fake cuda".into(),
            uuid: "00000000-0000-0000-0000-000000000000".into(),
            total_bytes: 1 << 26,
            compute_capability: (12, 0),
            sm_count: 48,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 49_152,
            shared_memory_max_bytes: 101_376,
            warp_size: 32,
            integrated: false,
            driver_version: 13_030,
            degraded: None,
        }],
    ))));
    registry
}

fn fake_amd_registry() -> DeviceRegistry {
    use faber_device_runtime::radix_device_amd::{AmdDeviceInfo, AmdRuntime, FakeAmdDriver};
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        vec![AmdDeviceInfo {
            ordinal: 0,
            name: "fake MI300X".into(),
            uuid: String::new(),
            pci_bus_id: "0000:c1:00.0".into(),
            gcn_arch: "gfx942".into(),
            total_bytes: 1 << 30,
            compute_units: 304,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 65_536,
            shared_memory_max_bytes: 65_536,
            warp_size: 64,
            integrated: false,
            driver_version: 60_443_484,
            degraded: None,
        }],
    ))));
    registry
}

/// One fake Metal device with KIR's Metal target (Apple subgroup width 32).
/// `radix_device_metal` is imported directly: the `faber_device_runtime`
/// re-export is macOS-gated, while the fake driver runs on any host OS.
fn fake_metal_registry() -> DeviceRegistry {
    use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(FakeMetalDriver::with_devices(
        vec![MetalDeviceInfo {
            name: "fake metal".into(),
            registry_id: 77,
            api_total_bytes: 96_000_000,
            max_threads_per_workgroup: 768,
            workgroup_shared_memory_min_bytes: 32_768,
            workgroup_shared_memory_max_bytes: 32_768,
            collective_width: 32,
            unified_memory: false,
            macos_major: 0,
            apple_gpu_family: 0,
        }],
    ))));
    registry
}

/// A registry with no Metal runtime at all.
fn missing_metal_registry() -> DeviceRegistry {
    DeviceRegistry::new()
}

fn run_single_metal_case(
    config: &Config,
    input: &Path,
    request: &ClifTestRequest,
    registry_factory: fn() -> DeviceRegistry,
) -> DeviceJitTestOutcome {
    let case_name = request
        .case_name
        .as_deref()
        .expect("metal case targets require a case_name");
    // Register the in-process Metal KIR emitter for this child, as the full
    // distribution does: without a built printer the Metal dispatcher refuses
    // lane kernels before any launch. Registration replaces any previous
    // handler for the target and opens no device.
    faber_cli::emitter_protocol::faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    device_test_hooks::run_single_test_case_on_metal_explicit(
        config,
        input,
        case_name,
        registry_factory,
    )
}

fn run_fake_amd(config: &Config, input: &Path, args: &[String]) -> DeviceJitTestOutcome {
    run_clif_jit_with_registry_explicit(
        config,
        input,
        args,
        DeviceSelection::Amd,
        CpuDeviceShape::default(),
        fake_amd_registry(),
    )
}

#[cfg(target_os = "macos")]
fn run_metal_span(
    config: &Config,
    input: &Path,
    args: &[String],
    span: faber_cli::device_cli::mir_session::MetalSpan,
    shape: CpuDeviceShape,
) -> DeviceJitTestOutcome {
    let registry = faber_cli::device_cli::mir_session::system_device_registry_spanning(span, 1);
    run_clif_jit_with_registry_explicit(
        config,
        input,
        args,
        DeviceSelection::Metal,
        shape,
        registry,
    )
}

fn run_fake_cuda(config: &Config, input: &Path, args: &[String]) -> DeviceJitTestOutcome {
    run_clif_jit_with_registry_explicit(
        config,
        input,
        args,
        DeviceSelection::Cuda,
        CpuDeviceShape::default(),
        fake_cuda_registry(),
    )
}

fn run_cuda_private_copies(
    config: &Config,
    input: &Path,
    args: &[String],
    shape: CpuDeviceShape,
    host_staged: bool,
) -> DeviceJitTestOutcome {
    let runtime = if host_staged {
        faber_device_runtime::radix_device_cuda::system_private_copies_host_staged_runtime()
    } else {
        faber_device_runtime::radix_device_cuda::system_private_copies_runtime()
    };
    let spanning = match runtime {
        Ok(spanning) => spanning,
        Err(err) => {
            return DeviceJitTestOutcome::Diagnostics(vec![
                faber_device_runtime::host_factory::host_error_diagnostic(&err),
            ]);
        }
    };
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(spanning));
    run_clif_jit_with_registry_explicit(config, input, args, DeviceSelection::Cuda, shape, registry)
}

fn finish_with_pre_exec_diagnostics(
    diagnostics: &[Diagnostic],
    diagnostics_out: Option<&Path>,
) -> ! {
    let summaries: Vec<ClifTestDiagnostic> = diagnostics
        .iter()
        .map(ClifTestDiagnostic::from_diagnostic)
        .collect();
    if let Some(path) = diagnostics_out
        && let Ok(encoded) = serde_json::to_string(&summaries)
    {
        let _ = std::fs::write(path, encoded);
    }
    for summary in &summaries {
        eprintln!("{}", summary.rendered);
    }
    std::process::exit(faber_cli::exit_status::SOFTWARE);
}

#[test]
fn clif_jit_test_child_runner() {
    let Ok(encoded) = std::env::var(CHILD_SPEC_ENV) else {
        return;
    };
    faber_cli::package::register_clif_runtime();
    let request: ClifTestRequest =
        serde_json::from_str(&encoded).expect("decode CLIF test request");
    let mut config = Config::default().with_target(Target::MirClif);
    if let Some(lib_home) = &request.library_home {
        config = config.with_library_home(lib_home.clone());
    }
    if request.host_kernels {
        config = config.with_host_kernels();
    }
    if request.deterministic {
        config = config.with_deterministic_kernels();
    }
    if request.providers_none {
        config.providers_none = true;
    }
    if request.no_fuse {
        config = config.with_no_fuse();
    }
    if request.safe_kernels {
        config = config.with_safe_kernels();
    }
    let _fold_guard = request.fold_override.map(|kind| {
        let policies = match kind {
            ClifFoldOverride::PointwiseOff => {
                faber_device_runtime::device::fold_override::DeviceFoldPolicies {
                    pointwise:
                        radix_kir_lower::pointwise_fusion::PointwiseFusionPolicy::ForceMaterialized,
                    resident_transposes:
                        radix_kir_lower::device_program::ResidentTransposePolicy::Fold,
                }
            }
            ClifFoldOverride::TransposeOff => {
                faber_device_runtime::device::fold_override::DeviceFoldPolicies {
                    pointwise: radix_kir_lower::pointwise_fusion::PointwiseFusionPolicy::Optimized,
                    resident_transposes:
                        radix_kir_lower::device_program::ResidentTransposePolicy::Materialized,
                }
            }
        };
        faber_device_runtime::device::fold_override::override_for_test(policies)
    });
    let shape = CpuDeviceShape {
        workers: request.cpu_workers.and_then(std::num::NonZeroU32::new),
        partitions: request
            .partitions
            .and_then(std::num::NonZeroU32::new)
            .unwrap_or(CpuDeviceShape::default().partitions),
    };

    device_test_hooks::set_receipt_hook(Some(record_test_receipt));

    println!("{STDOUT_BEGIN_MARKER}");
    std::io::stdout().flush().expect("flush stdout marker");

    let outcome = match request.target {
        ClifTestTarget::Cpu if request.cpu_lane_split_min_chunk_ns.is_some() => {
            let workers = request.cpu_workers.unwrap_or(1) as usize;
            let budget = std::num::NonZeroUsize::new(workers).expect("nonzero workers");
            let min_chunk_ns = request.cpu_lane_split_min_chunk_ns.unwrap();
            let mut registry = DeviceRegistry::new();
            registry.register(Box::new(
                faber_device_runtime::radix_device_cpu::CpuRuntime::new(
                    faber_device_runtime::device::CpuLaneEngine::shared(),
                    budget,
                )
                .with_lane_split(
                    faber_device_runtime::radix_device_cpu::LaneSplitPolicy { min_chunk_ns },
                ),
            ));
            run_clif_jit_with_registry_explicit(
                &config,
                &request.input,
                &request.args,
                DeviceSelection::Cpu,
                shape,
                registry,
            )
        }
        ClifTestTarget::FakeCuda => run_fake_cuda(&config, &request.input, &request.args),
        ClifTestTarget::FakeAmd => run_fake_amd(&config, &request.input, &request.args),
        ClifTestTarget::FakeMetalCase => {
            run_single_metal_case(&config, &request.input, &request, fake_metal_registry)
        }
        ClifTestTarget::MissingMetalCase => {
            run_single_metal_case(&config, &request.input, &request, missing_metal_registry)
        }
        #[cfg(target_os = "macos")]
        ClifTestTarget::MetalSpan => run_metal_span(
            &config,
            &request.input,
            &request.args,
            faber_cli::device_cli::mir_session::MetalSpan::Shared,
            shape,
        ),
        #[cfg(target_os = "macos")]
        ClifTestTarget::MetalPrivateCopies => run_metal_span(
            &config,
            &request.input,
            &request.args,
            faber_cli::device_cli::mir_session::MetalSpan::PrivateCopies,
            shape,
        ),
        ClifTestTarget::CudaPrivateCopies { host_staged } => {
            run_cuda_private_copies(&config, &request.input, &request.args, shape, host_staged)
        }
        ClifTestTarget::Host
        | ClifTestTarget::Cpu
        | ClifTestTarget::Metal
        | ClifTestTarget::Cuda
        | ClifTestTarget::Amd => {
            let selection = match request.target {
                ClifTestTarget::Host | ClifTestTarget::Cpu => DeviceSelection::Cpu,
                ClifTestTarget::Metal => DeviceSelection::Metal,
                ClifTestTarget::Cuda
                | ClifTestTarget::FakeCuda
                | ClifTestTarget::CudaPrivateCopies { .. } => DeviceSelection::Cuda,
                ClifTestTarget::Amd | ClifTestTarget::FakeAmd => DeviceSelection::Amd,
                ClifTestTarget::FakeMetalCase | ClifTestTarget::MissingMetalCase => {
                    DeviceSelection::Metal
                }
                #[cfg(target_os = "macos")]
                ClifTestTarget::MetalSpan | ClifTestTarget::MetalPrivateCopies => {
                    DeviceSelection::Metal
                }
            };
            run_clif_jit_on_device_explicit(
                &config,
                &request.input,
                &request.args,
                selection,
                shape,
            )
        }
    };

    match outcome {
        DeviceJitTestOutcome::Ran(never) => match never {},
        DeviceJitTestOutcome::KernelFree => {
            eprintln!("error: CLIF test runner received unexpected KernelFree outcome");
            std::process::exit(faber_cli::exit_status::SOFTWARE);
        }
        DeviceJitTestOutcome::Diagnostics(diagnostics) => {
            finish_with_pre_exec_diagnostics(&diagnostics, request.diagnostics_out.as_deref());
        }
    }
}
