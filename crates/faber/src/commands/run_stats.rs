//! JSON artifact schema and output sinks for `faber run` diagnostic statistics.
//!
//! `run` supplies runner observations, package identity, elapsed wall milliseconds, and the
//! intended exit status; device routes can attach a session receipt and cold-start phases.
//! The runner owns measurement, and the package layer owns discovery and device execution.
//! This module copies their owned values into serializable rows; device step IDs are local
//! to the reported MIR program. Function rows sort by module/name and intrinsic
//! rows by name. Device rows retain producer order, including bounded logs of completed work;
//! runtime buffer, partition, call, and completion identities are scoped to the reporting session.
//! Cluster receipt production lives in `package/cluster/runtime/stats.rs`, not in this serializer.
//!
//! Serde rejects unknown fields but does not validate discriminator strings, units, ordering,
//! or relationships between counters on deserialization. Constructors establish the current
//! labels and defaults. Optional/defaulted device fields allow older version-1 artifacts to
//! omit newer observations; absence is not evidence of zero work unless documented as such.
//! These observations are diagnostic-only, not benchmark acceptance measurements.
//!
//! Construction reads the clock; package metadata resolution reads package files. Emission
//! serializes before touching sinks, writes a compact unframed file first, then optionally
//! flushes a marker and JSON line to stdout. Errors are returned without rollback; the command
//! uses `exit_for_emit_error` to print a diagnostic and terminate. `test_stats` shares the meter
//! rows, timestamp helper, and framing sink but owns its own test-run schema.
//!
//! # Device timers: which overlap
//!
//! The `device` block mixes wall windows and the GPU's own clock. Read them as
//! follows; none of the overlapping ones may be summed.
//!
//! - `execution_ns`: the host entry-interpretation/device execution window, not a sum of
//!   per-runtime work and not the admission, preparation, or image-build phases.
//! - `runtime.blocking_wait_ns`: cumulative runtime-reported wall time in commit-and-wait
//!   calls (readbacks, syncs, and mid-encode commits). Aggregated partition/worker waits can
//!   overlap; this is not necessarily one elapsed interval within `execution_ns`.
//! - `host_blocked_ns`: runtime wait-counter deltas observed inside launch-encode windows,
//!   each capped at its window's wall time. A subset of `runtime.blocking_wait_ns`.
//! - `host_encode_ns`: launch-encode wall time with `host_blocked_ns` taken
//!   out. This is the host's own encode cost and is disjoint from
//!   `host_blocked_ns`.
//! - `launch_plan_ns`: pure launch entry/geometry/stage selection from bound shapes, a
//!   subset of `host_encode_ns`, disjoint from buffer staging and runtime launch calls.
//! - `launch_submit_ns`: host time in session launch calls minus their reported waits, also
//!   within `host_encode_ns`. CPU execution usually happens later, inside read/sync calls.
//! - `transfer_write_api_ns` / `transfer_read_api_ns`: tensor session-call windows, not
//!   complete staging phases. Read includes synchronization/execution; never add it to waits.
//! - `prepare_ns`, `image_build_ns`, `module_compile_ns`, `host_compile_ns`: cold startup,
//!   outside `execution_ns`; do not amortize these as though every launch repeats compilation.
//! - `gpu_busy_ns`: the GPU's own clock over completed device work; CUDA sums
//!   per-launch event durations and reports per-batch idle as `wall_ns - gpu_busy_ns`.
//! - `runtime.cpu_partitions.work`: CPU-only observations. `queue_residence_ns` sums
//!   enqueue-to-start intervals (which overlap across queued stages and can cover earlier pool
//!   windows), while `pool_wall_ns` measures dispatch plus result collection. Per-chunk binding
//!   decode, workspace setup, prepared-runner evaluation, and write-encode durations are elapsed
//!   worker wall intervals; `evaluation_ns` is the prepared-runner call window (it can include
//!   runner-internal setup), while `evaluator_invocations` counts actual MIR lane/call bodies
//!   entered. Parallel workers overlap one another and the enclosing pool wall window. Workspace
//!   setup overlaps binding decode on cache misses. These values are not thread CPU time and must
//!   not be subtracted or summed to infer an exclusive phase. `runtime_binding_decode_ns` is the
//!   runtime's argument-descriptor resolution; `binding_decode_ns` is CPU-engine MIR binding
//!   decode. None of these CPU counters or timings populate GPU fields.
//!
//! Versioning: `host_blocked_ns` was added at `format_version` 1 as an
//! optional field, the way `gpu_timer_available` was. An artifact without it
//! predates the split, and its `host_encode_ns` includes the blocked waits
//! (GPU time counted a second time), so it must not be read as a host cost.

use radix_mir_values::{FunctionStats, IntrinsicStats, RunnerStats};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Line preceding a compact run artifact on stdout; never included in the JSON file.
pub(crate) const STATS_MARKER: &str = "--- faber-run-stats ---";
/// Version written by both diagnostic schemas; optional additions still use version 1.
pub(crate) const FORMAT_VERSION: u32 = 1;
/// Historical runner label shared by run/test artifacts, not a target-selection request.
pub(crate) const ROUTE: &str = "scena";
/// Clock and unit label for host meter rows; timestamps use the separate system clock.
pub(crate) const CLOCK: &str = "monotonic-ns";
/// Name of the bounded duration sampler used by the runner.
pub(crate) const DURATION_METHOD: &str = "reservoir";
/// Maximum retained duration samples per function or intrinsic aggregate.
pub(crate) const DURATION_SIZE: u32 = 256;
/// Function self-time description; intrinsic rows instead approximate self time inclusively.
pub(crate) const SELF_TIME: &str = "child-subtracted via call stack";
/// Usage restriction carried in both run and test artifacts.
pub(crate) const NOTE: &str = "diagnostic only — never a bench-gate input";

/// Owned version-1 run artifact, including partial observations from a failed execution.
///
/// Constructors supply the discriminator and meter labels and sort host rows; direct field writes
/// and deserialization can bypass those conventions. `device` and `cold_start` are independently
/// optional additions, not proof of successful execution; consult `run.exit`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct RunStatsArtifact {
    /// Discriminator set to `faber-run-stats` by the constructor.
    pub(crate) kind: String,
    /// Schema version; current constructors write `FORMAT_VERSION`.
    pub(crate) format_version: u32,
    /// UTC creation time, or `unknown-time` if the system clock precedes the Unix epoch.
    pub(crate) generated_at: String,
    /// Compiler package version and optional source revision.
    pub(crate) faber: FaberMetadata,
    /// Discovered package label and entry path.
    pub(crate) package: PackageMetadata,
    /// Historical runner-route label `scena`, also used when device metadata is attached.
    pub(crate) route: String,
    /// Host execution engine selected for this run (for example `runner`, `clif-jit`, or `device`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) host_engine: Option<String>,
    /// Compile-time JIT skip/decline reason, absent when the JIT executed the host program.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) decline_reason: Option<String>,
    /// Kernel execution engine when the program dispatched kernels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kernel_engine: Option<String>,
    /// Kernel worker count when a kernel engine was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) workers: Option<u32>,
    /// Kernel partition count when a kernel engine was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) partitions: Option<u32>,
    /// Caller-supplied wall duration and intended process status.
    pub(crate) run: RunMetadata,
    /// Clock, duration-sampling, and self-time interpretation shared by all host rows.
    pub(crate) meter: MeterMetadata,
    /// Observed module/name aggregates, sorted by that pair; empty means no recorded rows.
    pub(crate) functions: Vec<FunctionMetadata>,
    /// Observed intrinsic aggregates sorted by name; empty does not prove success.
    pub(crate) intrinsics: Vec<IntrinsicMetadata>,
    /// Optional device-session receipt; absent on runs without one and in older artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device: Option<DeviceMetadata>,
    /// Recognized step function IDs, names and observed entry counts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) device_step_counts: Vec<DeviceStepCount>,
    /// Optional device preparation/execution phases; absent when the caller supplies none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cold_start: Option<ColdStartMetadata>,
}

/// One recognized step function in this run's MIR and its observed entries.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceStepCount {
    /// Program-local MIR function ID.
    pub(crate) function_id: u32,
    /// Source function name, or its ID if unnamed.
    pub(crate) name: String,
    /// Fresh invocations, including dispatched calls.
    pub(crate) count: u64,
}

/// Device image preparation and execution phase times, in host wall nanoseconds.
///
/// Copied from the package phase receipt. These phases describe preparation as well as execution,
/// not GPU-only time. Package analysis and MIR lowering are separate source-preparation windows.
/// `emission_ns` and `ptx_compile_ns` are image-build detail, not extra totals.
/// Metal library compilation and pipeline creation are disjoint backend-observed sub-windows
/// nested in `module_compile_ns`, not additional totals to sum with it. `model_upload_ns` and
/// `model_bytes_uploaded` describe execution-adjacent device traffic and can overlap
/// `execution_ns`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ColdStartMetadata {
    /// Host JIT emission/compilation wall time; zero when the host is interpreted.
    #[serde(default)]
    pub(crate) host_compile_ns: u64,
    /// Wall nanoseconds spent in package semantic analysis.
    #[serde(default)]
    pub(crate) package_analysis_ns: u64,
    /// Wall nanoseconds in qualification, linking, MIR lowering, and MIR validation.
    #[serde(default)]
    pub(crate) mir_lowering_ns: u64,
    /// Exclusive construction windows by source kernel in the final successful build.
    /// Shared shape folding, wiring, validation, and backend emission are excluded.
    #[serde(default)]
    pub(crate) image_kernel_construction_ns: std::collections::BTreeMap<String, u64>,
    /// Wall nanoseconds spent constructing the complete device image.
    pub(crate) image_build_ns: u64,
    /// Emitted kernel-unit count over which image construction is amortized.
    #[serde(default)]
    pub(crate) image_kernel_count: u64,
    /// `image_build_ns / image_kernel_count`, or zero when no kernels were emitted.
    #[serde(default)]
    pub(crate) image_build_ns_per_kernel: u64,
    /// Image-emission wall nanoseconds within image preparation.
    pub(crate) emission_ns: u64,
    /// PTX compilation wall nanoseconds reported during image preparation.
    pub(crate) ptx_compile_ns: u64,
    /// Metal source-to-library compilation; zero on other or unobserved backends.
    #[serde(default)]
    pub(crate) metal_library_compile_ns: u64,
    /// Metal compute-pipeline creation, excluding source compilation and entry lookup.
    /// Zero on other or unobserved backends. A sub-window of `module_compile_ns`.
    #[serde(default)]
    pub(crate) metal_pipeline_compile_ns: u64,
    /// Wall nanoseconds spent compiling image modules onto the session.
    pub(crate) module_compile_ns: u64,
    /// Host wall nanoseconds the device runtime spent inside driver module
    /// loads (CUDA `cuModuleLoadDataEx` JIT plus entry resolution). Cumulative
    /// over the run; includes lazily compiled KIR class modules, so it can
    /// overlap `execution_ns`. A module-cache hit adds nothing.
    #[serde(default)]
    pub(crate) cuda_driver_module_load_ns: u64,
    /// Host wall nanoseconds inside the first-use device-upload calls. "Model"
    /// means every buffer sent to the device for the first time in the run,
    /// inputs included; stale re-uploads and relayout re-sends are excluded.
    #[serde(default)]
    pub(crate) model_upload_ns: u64,
    /// Device bytes sent by first-use uploads (every buffer sent once,
    /// inputs included); never counts stale re-uploads or relayout re-sends.
    #[serde(default)]
    pub(crate) model_bytes_uploaded: u64,
    /// Whether the run reused an already-open device session. Always `false`:
    /// every current route opens a fresh session per run.
    #[serde(default)]
    pub(crate) session_reuse: bool,
    /// Wall nanoseconds in the host/device execution window, not GPU-only time.
    pub(crate) execution_ns: u64,
}

/// Device-session timings and traffic copied from a run receipt.
///
/// Host wall intervals can overlap GPU time and each other as described in the module header.
/// Unsupported timers can report zero; availability fields distinguish that from measured work.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceMetadata {
    /// Wall nanoseconds spent opening and admitting the device session.
    pub(crate) admit_ns: u64,
    /// Wall nanoseconds spent analyzing and lowering the package before device work.
    pub(crate) prepare_ns: u64,
    /// Host JIT compilation before execution; absent in older artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) host_compile_ns: Option<u64>,
    /// Wall nanoseconds spent constructing the per-kernel device image.
    pub(crate) image_build_ns: u64,
    /// Wall nanoseconds spent compiling image modules onto the session.
    pub(crate) module_compile_ns: u64,
    /// The session window: host interpretation plus device execution. This is
    /// not GPU time; read `gpu_busy_ns` for that. See the module docs for
    /// which device timers overlap.
    pub(crate) execution_ns: u64,
    /// GPU nanoseconds of completed device work (CUDA launch durations or
    /// Metal command-buffer intervals). 0 when the driver cannot read a device clock.
    pub(crate) gpu_busy_ns: u64,
    /// Receipt's timing-coverage label: `per-launch`, `partial`, or `unavailable`.
    /// No timed launches yields `unavailable`, even if timer probing succeeded.
    pub(crate) gpu_timing: String,
    /// Launches for which the runtime measured a GPU duration.
    pub(crate) timed_launches: u64,
    /// Launches without a measured GPU duration; zero GPU time need not mean no work.
    pub(crate) untimed_launches: u64,
    /// `None` before probing or in older artifacts; `Some` records the probe result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_timer_available: Option<bool>,
    /// Optional per-command-buffer sampled-launch bound, not a whole-run limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_sample_launch_capacity: Option<u64>,
    /// Host time spent encoding launches (argument binding, buffer binding,
    /// launch encode). Excludes `host_blocked_ns`. Present with
    /// `host_blocked_ns`; an artifact without that field predates the split
    /// and its `host_encode_ns` includes the blocked waits (GPU time counted
    /// a second time), so it is not a host cost.
    pub(crate) host_encode_ns: u64,
    /// Pure launch-entry/geometry planning within host encode time. No session I/O or execution.
    /// Absent in artifacts predating the split; absence is not a measured zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) launch_plan_ns: Option<u64>,
    /// Session launch-call host time within host encode time, excluding reported blocking waits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) launch_submit_ns: Option<u64>,
    /// Runtime-reported blocking-wait deltas inside launch-encode windows, in host nanoseconds,
    /// capped at each window's elapsed time. A subset of `runtime.blocking_wait_ns`, which also
    /// counts waits outside encoding; never add the two. Absent in artifacts written before the
    /// split; zero when the runtime keeps no wait clock (CPU, CUDA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) host_blocked_ns: Option<u64>,
    /// Host wall nanoseconds inside tensor-upload `DeviceSession::write` calls. Excludes host
    /// value encoding/staging before the call and device-buffer allocation; overlaps
    /// `host_encode_ns` when a write occurs while binding a launch.
    #[serde(default)]
    pub(crate) transfer_write_api_ns: u64,
    /// Host wall nanoseconds inside tensor-readback `DeviceSession::read` calls. Includes any
    /// synchronization performed by the read; overlaps `runtime.blocking_wait_ns` and must not
    /// be added to it.
    #[serde(default)]
    pub(crate) transfer_read_api_ns: u64,
    /// Cumulative host bytes fresh kernel-output twins materialized during
    /// the run: a launch allocates no host array for its output (the twin is
    /// deferred zeros) and the first host read that needs real bytes
    /// materializes it once. A steady launch loop that reads one element
    /// reports the same figure regardless of its iteration count.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) host_fresh_output_bytes: u64,
    /// Host-to-device writes, counting first uploads and re-uploads.
    pub(crate) uploads: u64,
    /// Device-to-host range reads recorded by the dispatcher.
    pub(crate) downloads: u64,
    /// Bytes transferred by the dispatcher's uploads, cumulative over the run.
    pub(crate) uploaded_bytes: u64,
    /// Bytes of first-use buffers the device cleared itself instead of
    /// receiving an upload (fresh zero tensors), cumulative over the run.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) device_cleared_bytes: u64,
    /// Bytes transferred by the dispatcher's range reads, cumulative over the run.
    pub(crate) downloaded_bytes: u64,
    /// Adapter counters and resource snapshot accompanying these dispatcher measurements.
    pub(crate) runtime: DeviceRuntimeMetadata,
    /// Per-entry GPU attribution in runtime order; empty when no entry timings are reported.
    pub(crate) entries: Vec<DeviceEntryMetadata>,
    /// Worker identities and completed-work receipts, absent outside cluster placement or when
    /// an older artifact omitted them. Presence alone does not certify every configured worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cluster: Option<DeviceClusterMetadata>,
    /// The kernels KIR launched and the row kernels it does not lower yet;
    /// absent when the run had neither and in artifacts from before the block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kir: Option<DeviceKirMetadata>,
    /// Streaming accounting; defaults for device-stat artifacts written before this block.
    #[serde(default)]
    pub(crate) stream: DeviceStreamMetadata,
}

/// Chunked-streaming counters and eligibility audit copied from the device receipt.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct DeviceStreamMetadata {
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) chunk_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) inter_chunk_idle_ns: Option<u64>,
    pub(crate) launches: u64,
    pub(crate) chunks: u64,
    pub(crate) h2d_bytes: u64,
    pub(crate) d2h_bytes: u64,
    #[serde(default)]
    pub(crate) fallbacks: Vec<DeviceStreamFallbackMetadata>,
}

/// Aggregated reason a stream-eligible candidate remained on the existing dispatch path.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceStreamFallbackMetadata {
    pub(crate) entry: String,
    pub(crate) reason: String,
    pub(crate) calls: u64,
}

/// Which kernels ran from KIR programs (`device.kir`): the evidence a check
/// needs that a call launched its KIR class program and not an older body.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceKirMetadata {
    /// Calls KIR launched, by entry and class program.
    pub(crate) launches: Vec<DeviceKirLaunchMetadata>,
    /// Row kernels in a form KIR does not lower yet; they ran their existing
    /// body.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) not_yet: Vec<DeviceKirNotYetMetadata>,
    /// Session launches the stages of KIR calls made: a call launches one per stage of its
    /// class program. With each old-path row's `launches`, this covers `runtime.launch_count`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) stage_launches: u64,
    /// Kernel calls whose launch was not KIR's: the entry, the device, the calls, the session
    /// launches they made and why. A kernel on the existing body because KIR declined its
    /// form also appears in `not_yet`; this list covers every other way to an older body.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) old_path: Vec<DeviceOldPathMetadata>,
}

/// Calls of one kernel whose launch ran an older body instead of a KIR class program.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceOldPathMetadata {
    pub(crate) entry: String,
    pub(crate) target: String,
    /// Kernel calls that ran the older body.
    pub(crate) calls: u64,
    /// Session launches those calls made; one call can make several (stages) or none (a
    /// reduction fused into its producer's launch).
    pub(crate) launches: u64,
    pub(crate) reason: String,
    /// KIR refusal class (impossible, not_yet, internal), if KIR declined this entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) class: Option<String>,
}

/// Calls of one kernel that KIR launched through one class program.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceKirLaunchMetadata {
    pub(crate) entry: String,
    pub(crate) class: String,
    pub(crate) target: String,
    pub(crate) calls: u64,
}

/// A row kernel KIR does not lower yet, with the form by name.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceKirNotYetMetadata {
    pub(crate) entry: String,
    pub(crate) form: String,
    /// KIR refusal class: impossible, not_yet, or internal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) class: Option<String>,
}

impl DeviceKirMetadata {
    /// The block of a receipt, or `None` when it had no KIR launch and no
    /// not-yet-lowered row kernel.
    #[cfg(feature = "device-runtime")]
    fn from_receipt(receipt: &faber_cli::package::mir::DeviceRunReceipt) -> Option<Self> {
        if receipt.kir_launches.is_empty()
            && receipt.kir_not_yet.is_empty()
            && receipt.old_path.is_empty()
        {
            return None;
        }
        Some(Self {
            launches: receipt
                .kir_launches
                .iter()
                .map(|launch| DeviceKirLaunchMetadata {
                    entry: launch.entry.clone(),
                    class: launch.class.clone(),
                    target: launch.target.clone(),
                    calls: launch.calls,
                })
                .collect(),
            not_yet: receipt
                .kir_not_yet
                .iter()
                .map(|row| DeviceKirNotYetMetadata {
                    entry: row.entry.clone(),
                    form: row.form.clone(),
                    class: Some(row.class.as_str().to_owned()),
                })
                .collect(),
            stage_launches: receipt.kir_stage_launches,
            old_path: receipt
                .old_path
                .iter()
                .map(|row| DeviceOldPathMetadata {
                    entry: row.entry.clone(),
                    target: row.target.clone(),
                    calls: row.calls,
                    launches: row.launches,
                    reason: row.reason.clone(),
                    class: row.class.map(|c| c.as_str().to_owned()),
                })
                .collect(),
        })
    }
}

/// Cluster topology and worker observations copied from one runtime snapshot.
///
/// Configured counts describe the requested topology, not measured concurrency. Worker receipts
/// carry actual runtime threads and completed physical ranges; logical calls can span several
/// such ranges or reduction stages. This schema does not validate topology, recompute totals,
/// or authenticate identities and digests read from JSON.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceClusterMetadata {
    /// Worker snapshots in producer order; an empty list supplies no worker-level evidence.
    pub(crate) workers: Vec<DeviceClusterWorkerMetadata>,
    /// Lowercase hex SHA-256 of the runtime's most recently prepared module image (64 digits).
    /// Copied from the receipt, not recomputed here; not the compiler executable's build identity.
    pub(crate) worker_image_sha256: String,
    /// Logical field payload bytes delivered per source-to-destination range, including repeats.
    pub(crate) field_bytes: u64,
    /// Subset of field payload crossing worker endpoints; excludes protocol/framing overhead.
    pub(crate) network_field_bytes: u64,
    /// Worker count requested by the cluster configuration, not inferred from `workers.len()`.
    pub(crate) configured_workers: u64,
    /// Total partition count from the configured topology, not the number of completed ranges.
    pub(crate) global_partitions: u64,
    /// Total configured thread budget; compare worker `threads` for observed runtime counts.
    pub(crate) global_threads: u64,
    /// Logical operations whose effects completed, counted independently of physical stages.
    pub(crate) completed_logical_calls: u64,
}

/// One worker's identity, resource snapshot, and cumulative execution/traffic counters.
///
/// `worker_id` and `incarnation` identify the configured member; `process_id` is an OS observation,
/// not a portable identity. Resource bytes and high-water marks are not cumulative traffic.
/// Traffic categories overlap: a local transfer or reduction also reads worker resources, so
/// summing all byte fields does not yield unique payload volume. Wait times across concurrent
/// partitions or workers likewise must not be treated as elapsed run wall time.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceClusterWorkerMetadata {
    /// Worker identifier in the configured cluster membership, not a vector index.
    pub(crate) worker_id: u64,
    /// Lowercase hex encoding of the member's 16-byte incarnation token (32 digits).
    pub(crate) incarnation: String,
    /// OS process ID reported by this worker; separate workers can reside on different hosts.
    pub(crate) process_id: u32,
    /// Observed CPU runtime workers summed across partitions; zero without such observations.
    pub(crate) threads: u64,
    /// Requested thread budget summed across the worker's configured partitions.
    pub(crate) configured_threads: u64,
    /// Owned partition snapshots in producer order; empty means none were supplied.
    pub(crate) partitions: Vec<DeviceClusterPartitionMetadata>,
    /// Whole-run completed totals by partition/entry, including launches omitted from the log.
    pub(crate) entries: Vec<DeviceClusterEntryMetadata>,
    /// Bounded completed-range log in receipt order; empty does not prove no launches.
    pub(crate) launches: Vec<DeviceClusterLaunchMetadata>,
    /// Completed physical launch ranges, including those absent from the bounded log.
    pub(crate) completed_launches: u64,
    /// Completed physical launches omitted after the worker's log reached its bound.
    pub(crate) unlogged_launches: u64,
    /// Partial reduction operations acknowledged by this worker, not kernel launches.
    pub(crate) completed_reductions: u64,
    /// Sum of command submissions reported by the worker's partition runtimes.
    pub(crate) command_submit_count: u64,
    /// Sum of blocking waits reported by the worker's partition runtimes.
    pub(crate) blocking_wait_count: u64,
    /// Sum of partition-runtime blocking wall nanoseconds; concurrent waits can overlap.
    pub(crate) blocking_wait_ns: u64,
    /// Live bytes in the worker's resource table at inspection, excluding module-image payloads.
    pub(crate) allocated_bytes: u64,
    /// High-water mark of the worker resource-table bytes; not lowered on release.
    pub(crate) peak_allocated_bytes: u64,
    /// Allocation calls reported by partition runtimes, distinct from resource-table occupancy.
    pub(crate) allocation_calls: u64,
    /// Number of worker-scoped module uploads performed for this worker node.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) module_uploads: u64,
    /// Cumulative accepted image-chunk payload bytes, excluding transport framing.
    pub(crate) artifact_bytes: u64,
    /// Resource-read bytes, including reads performed for local transfers and reductions.
    pub(crate) read_bytes: u64,
    /// Resource-write bytes, including writes performed for local transfers.
    pub(crate) write_bytes: u64,
    /// Peer-transfer payload bytes recorded as sent by this worker.
    pub(crate) peer_sent_bytes: u64,
    /// Peer-transfer payload bytes recorded as received by this worker.
    pub(crate) peer_received_bytes: u64,
    /// Payload bytes copied between distinct resources within this worker.
    pub(crate) local_transfer_bytes: u64,
    /// Input bytes scanned for completed partial reductions, not result-message bytes.
    pub(crate) reduction_bytes: u64,
}

/// One owned partition's runtime resources and completed physical launch count.
///
/// Runtime allocation accounting is distinct from the parent worker's resource table. Thread
/// budgets do not prove CPU affinity or exclusive cores, and a scheduled range is not completion.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceClusterPartitionMetadata {
    /// Partition identifier in the cluster topology, not an index into this snapshot's vector.
    pub(crate) id: u32,
    /// Observed CPU worker count for this runtime; zero when no CPU coverage is reported.
    pub(crate) threads: u64,
    /// Priority-class spellings observed on runtime threads, copied in producer order.
    /// Empty when not supplied, including older rows that predate this defaulted field.
    #[serde(default)]
    pub(crate) worker_priorities: Vec<String>,
    /// Requested thread budget for this partition, independent of observed `threads`.
    pub(crate) configured_threads: u64,
    /// Live buffer bytes reported by the partition runtime at inspection.
    pub(crate) allocated_bytes: u64,
    /// Runtime's high-water mark of live allocated bytes.
    pub(crate) peak_allocated_bytes: u64,
    /// Buffer allocation calls reported by the runtime, excluding pooled reuse.
    pub(crate) allocation_calls: u64,
    /// Buffer release calls reported by the runtime, excluding parking for reuse.
    pub(crate) release_calls: u64,
    /// Physical launch ranges this partition completed, including ranges omitted from the log.
    pub(crate) completed_launches: u64,
    /// GPU busy nanoseconds attributed to this partition by its worker runtime.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) gpu_busy_ns: u64,
}

/// One physical lane range logged after its worker runtime completed and synchronized it.
///
/// Several rows can belong to the same logical call, including interior/boundary splits. This is
/// a bounded completion log, not an exhaustive launch trace or a timestamped performance sample.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceClusterLaunchMetadata {
    /// Owning partition identifier in the cluster topology.
    pub(crate) partition: u32,
    /// Runtime entry name executed for this range.
    pub(crate) entry: String,
    /// Session-local logical operation identifier shared by its physical launch ranges.
    pub(crate) logical_call: u64,
    /// First lane in the global logical domain, not a byte offset into a partition allocation.
    pub(crate) start: u64,
    /// Number of completed lanes; the half-open range is `[start, start + len)`.
    /// This projection does not check `start + len` for overflow.
    pub(crate) len: u64,
    /// Protocol completion identifier, not a duration or wall-clock timestamp.
    pub(crate) completion: u64,
}

/// Whole-run completed totals for one partition/entry pair, beyond the bounded range log.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceClusterEntryMetadata {
    /// Owning partition identifier in the cluster topology.
    pub(crate) partition: u32,
    /// Runtime entry name used with `partition` as the aggregation key.
    pub(crate) entry: String,
    /// Completed physical ranges, not the number of logical calls invoking this entry.
    pub(crate) completed_launches: u64,
    /// Sum of completed range lengths; repeated calls can count the same logical lanes again.
    pub(crate) completed_lanes: u64,
}

#[cfg(feature = "device-runtime")]
impl DeviceClusterMetadata {
    /// Own a runtime cluster snapshot without querying workers or changing row order.
    ///
    /// Fixed-size identity and digest bytes become lowercase hex; strings and nested vectors are
    /// copied without validation, sorting, or reconciliation with configured counts. No digest is
    /// calculated here. An empty worker list is preserved rather than synthesized from topology.
    pub(crate) fn from_stats(stats: &radix_device_core::runtime::ClusterStats) -> Self {
        Self {
            workers: stats
                .workers
                .iter()
                .map(|worker| DeviceClusterWorkerMetadata {
                    worker_id: worker.worker_id,
                    incarnation: handroll::hex(&worker.incarnation),
                    process_id: worker.process_id,
                    threads: worker.threads,
                    configured_threads: worker.configured_threads,
                    partitions: worker
                        .partitions
                        .iter()
                        .map(|partition| DeviceClusterPartitionMetadata {
                            id: partition.id,
                            threads: partition.threads,
                            worker_priorities: partition.worker_priorities.clone(),
                            configured_threads: partition.configured_threads,
                            allocated_bytes: partition.allocated_bytes,
                            peak_allocated_bytes: partition.peak_allocated_bytes,
                            allocation_calls: partition.allocation_calls,
                            release_calls: partition.release_calls,
                            completed_launches: partition.completed_launches,
                            gpu_busy_ns: partition.gpu_busy_ns,
                        })
                        .collect(),
                    entries: worker
                        .entries
                        .iter()
                        .map(|entry| DeviceClusterEntryMetadata {
                            partition: entry.partition,
                            entry: entry.entry.clone(),
                            completed_launches: entry.completed_launches,
                            completed_lanes: entry.completed_lanes,
                        })
                        .collect(),
                    launches: worker
                        .launches
                        .iter()
                        .map(|launch| DeviceClusterLaunchMetadata {
                            partition: launch.partition,
                            entry: launch.entry.clone(),
                            logical_call: launch.logical_call,
                            start: launch.start,
                            len: launch.len,
                            completion: launch.completion,
                        })
                        .collect(),
                    completed_launches: worker.completed_launches,
                    unlogged_launches: worker.unlogged_launches,
                    completed_reductions: worker.completed_reductions,
                    command_submit_count: worker.command_submit_count,
                    blocking_wait_count: worker.blocking_wait_count,
                    blocking_wait_ns: worker.blocking_wait_ns,
                    allocated_bytes: worker.allocated_bytes,
                    peak_allocated_bytes: worker.peak_allocated_bytes,
                    allocation_calls: worker.allocation_calls,
                    module_uploads: worker.module_uploads,
                    artifact_bytes: worker.artifact_bytes,
                    read_bytes: worker.read_bytes,
                    write_bytes: worker.write_bytes,
                    peer_sent_bytes: worker.peer_sent_bytes,
                    peer_received_bytes: worker.peer_received_bytes,
                    local_transfer_bytes: worker.local_transfer_bytes,
                    reduction_bytes: worker.reduction_bytes,
                })
                .collect(),
            worker_image_sha256: handroll::hex(&stats.worker_image_sha256),
            field_bytes: stats.field_bytes,
            network_field_bytes: stats.network_field_bytes,
            configured_workers: stats.configured_workers,
            global_partitions: stats.global_partitions,
            global_threads: stats.global_threads,
            completed_logical_calls: stats.completed_logical_calls,
        }
    }
}

/// Runtime snapshot: cumulative counters plus live resources at the receipt boundary.
///
/// Values are supplied by runtime adapters, not inferred from logical launch receipts. Fields with
/// serde defaults read as zero or empty in older artifacts and do not certify measurement there.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceRuntimeMetadata {
    /// CPU-device dispatches, cumulative; zero on GPU runtimes.
    #[serde(default)]
    pub(crate) cpu_launch_count: u64,
    /// GPU kernel launches, cumulative; zero on CPU runtimes.
    #[serde(default)]
    pub(crate) gpu_launch_count: u64,
    /// Sum of `cpu_launch_count` and `gpu_launch_count`.
    pub(crate) launch_count: u64,
    /// Actually committed command buffers; one flush can contain many launches.
    pub(crate) command_submit_count: u64,
    /// Blocking waits actually performed by the runtime.
    pub(crate) blocking_wait_count: u64,
    /// Cumulative runtime-reported blocking wall nanoseconds, not an independent phase total.
    pub(crate) blocking_wait_ns: u64,
    /// Compiled modules live at the snapshot boundary.
    pub(crate) live_modules: u64,
    /// Device buffers live at the snapshot boundary, excluding parked reusable buffers.
    pub(crate) live_buffers: u64,
    /// Bytes backing live device buffers, excluding the separate buffer pool.
    pub(crate) allocated_bytes: u64,
    /// High-water mark of live allocated bytes; releasing a buffer does not lower it.
    pub(crate) peak_allocated_bytes: u64,
    /// Device buffer allocation calls reaching the driver, excluding reuse of pooled buffers.
    /// Defaults to zero when absent in older artifacts; that default does not prove no allocation.
    #[serde(default)]
    pub(crate) buffer_alloc_count: u64,
    /// Device buffer release calls that reached the driver; parking a
    /// released buffer for reuse is not one, while evicting a parked buffer
    /// under budget pressure is.
    #[serde(default)]
    pub(crate) buffer_release_count: u64,
    /// Allocations served from the runtime's buffer pool: no driver call.
    #[serde(default)]
    pub(crate) buffer_pool_hits: u64,
    /// Buffers parked in the runtime's buffer pool at the end of the run.
    #[serde(default)]
    pub(crate) buffer_pool_buffers: u64,
    /// Bytes parked in the pool at the end of the run: real device memory
    /// (it counts against the budget) backing no live buffer.
    #[serde(default)]
    pub(crate) buffer_pool_bytes: u64,
    /// Cumulative bytes pushed through runtime writes.
    pub(crate) host_to_device_bytes: u64,
    /// Cumulative bytes pulled through runtime reads.
    pub(crate) device_to_host_bytes: u64,
    /// Multi-partition logical-device accounting, or `None` for a runtime without that report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) span: Option<DeviceSpanMetadata>,
    /// The CPU runtime's completed-launch partition coverage (the CPU's own
    /// one-shared-store model); absent on every other runtime and in
    /// artifacts from before the block existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cpu_partitions: Option<DeviceCpuPartitionMetadata>,
    /// Per-retired-batch GPU work/idle accounting, when provided by the device.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) gpu_steps: Vec<DeviceGpuStepMetadata>,
}

/// The CPU runtime's partition coverage (`device.runtime.cpu_partitions`):
/// how its launches split workgroups over the one shared buffer store's
/// partitions, and how much of each split actually completed. Local
/// shared-memory execution coverage only — not particle-state slab readiness,
/// per-partition buffer ownership (the store is shared) or physical-cluster
/// and GPU launch-mode evidence.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceCpuPartitionMetadata {
    /// Logical CPU partitions; zero before a CPU device has opened.
    pub(crate) partitions: u64,
    /// Total workers of the one shared worker pool.
    pub(crate) workers: u64,
    /// Priority classes observed on actual runtime threads after applying scheduling policy.
    /// Empty when not reported, including artifacts predating this defaulted field.
    #[serde(default)]
    pub(crate) worker_priorities: Vec<String>,
    /// The memory model; the CPU runtime spells it `shared-store`.
    pub(crate) memory_model: String,
    /// The per-launch log's bound; launches past it are per-entry totals only.
    pub(crate) launch_log_bound: u64,
    /// Launches retained in the bounded per-launch log.
    pub(crate) logged_launches: u64,
    /// Launches dropped by the bound: their coverage cannot be certified
    /// per-launch.
    pub(crate) unlogged_launches: u64,
    /// Whole-run coverage by entry name, including launches omitted from the bounded log.
    pub(crate) entries: Vec<DeviceCpuEntryCoverage>,
    /// Bounded coverage rows in launch order; empty does not imply no launches.
    pub(crate) launches: Vec<DeviceCpuLaunchCoverage>,
    /// CPU logical/stage/chunk accounting and elapsed phase timings; absent in older receipts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) work: Option<DeviceCpuWorkMetadata>,
}

/// CPU-only work counters and host elapsed-phase totals.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceCpuWorkMetadata {
    pub(crate) logical_calls: u64,
    pub(crate) stage_launches: u64,
    pub(crate) planned_chunks: u64,
    pub(crate) started_chunks: u64,
    pub(crate) completed_chunks: u64,
    pub(crate) observed_chunks: u64,
    pub(crate) unobserved_chunks: u64,
    pub(crate) evaluator_invocations: u64,
    /// Lanes a compiled native chunk executor ran; the difference to
    /// `evaluator_invocations` ran through the interpreted engine.
    pub(crate) native_evaluations: u64,
    pub(crate) idle_chunks: u64,
    pub(crate) submissions: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) queue_residence_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) pool_wall_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) runtime_binding_decode_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) binding_decode_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) workspace_setup_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) evaluation_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) write_encode_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) validation_writeback_ns: Option<u64>,
}

/// Per-entry CPU coverage totals over a whole run.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceCpuEntryCoverage {
    /// Runtime entry name used to aggregate launches.
    pub(crate) entry: String,
    /// All launches of this entry, whether retained in the bounded log or not.
    pub(crate) launches: u64,
    /// Launches of this entry retained in the bounded log.
    pub(crate) logged_launches: u64,
    /// Workgroups assigned across all launches of the entry.
    pub(crate) scheduled_workgroups: u64,
    /// Workgroups whose chunks completed and committed across those launches.
    pub(crate) completed_workgroups: u64,
    /// Launches for which every scheduled workgroup completed and committed.
    pub(crate) complete_launches: u64,
    /// Launches that faulted, including recoverable stops or refused writes.
    pub(crate) faulted_launches: u64,
    /// Sum of overlapping worker evaluation windows, not exclusive CPU time.
    /// Do not subtract this from `runtime.cpu_partitions.work.evaluation_ns`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) evaluation_ns: Option<u64>,
}

/// One CPU launch's coverage: the scheduled per-partition workgroup ranges
/// and the completed prefixes that actually ran and committed. Scheduled and
/// completed are reported distinctly, so a planned range alone can never
/// certify execution.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceCpuLaunchCoverage {
    /// Runtime launch identifier, meaningful within this coverage report.
    pub(crate) launch: u64,
    /// Entry name for this launch.
    pub(crate) entry: String,
    /// Total workgroup count, the product of the launch grid dimensions.
    pub(crate) workgroups: u64,
    /// Every partition the plan gave work to, in partition order; a
    /// partition with no workgroups has no row.
    pub(crate) partitions: Vec<DeviceCpuLaunchPartitionCoverage>,
    /// Every scheduled workgroup completed and committed.
    pub(crate) complete: bool,
    /// A chunk faulted, stopped at a recoverable site, or the launch was
    /// refused before its writes landed.
    pub(crate) faulted: bool,
}

/// One partition's share of one CPU launch: `[start, end)` workgroup ranges.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceCpuLaunchPartitionCoverage {
    /// Partition index in the CPU logical device.
    pub(crate) partition: u64,
    /// Half-open `[start, end)` workgroup range assigned to the partition.
    pub(crate) scheduled: [u64; 2],
    /// Half-open completed-and-committed prefix of `scheduled`; may be empty.
    pub(crate) completed: [u64; 2],
}

/// GPU busy and idle accounting for one retired launch batch.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceGpuStepMetadata {
    /// Launches in this retired batch.
    pub(crate) launches: u64,
    /// Launches whose event pair yielded a device duration.
    pub(crate) timed_launches: u64,
    /// Sum of measured GPU launch durations in nanoseconds, not host execution time.
    pub(crate) gpu_busy_ns: u64,
    /// Optional first-start through last-completion device interval, including idle gaps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) wall_ns: Option<u64>,
    /// `wall_ns - gpu_busy_ns` only when boundaries and every launch duration were measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) idle_ns: Option<u64>,
}

/// Partition traffic and launch modes of a spanned logical device.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSpanMetadata {
    /// Number of partitions spanned by the logical device.
    pub(crate) partitions: u64,
    /// Total bytes moved between partitions, split into peer and host-staged bytes below.
    pub(crate) moved_bytes: u64,
    /// Transport calls, counted per source range and destination partition.
    pub(crate) transfers: u64,
    /// Host-write bytes copied into replicas beyond the first partition.
    pub(crate) replica_write_bytes: u64,
    /// Launches divided over partitions by lane range.
    pub(crate) split_launches: u64,
    /// Launches executed whole on every partition over coherent replicas.
    pub(crate) replicated_launches: u64,
    /// Launches executed only on the first partition, with writes broadcast afterwards.
    pub(crate) first_launches: u64,
    /// Bytes that moved device to device (peer and same-device pairs).
    #[serde(default)]
    pub(crate) peer_bytes: u64,
    /// Bytes that moved between cluster worker endpoints (`ClusterPeer` links).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) network_bytes: u64,
    /// Bytes that moved through host memory (host-staged pairs and the fault
    /// words the combine gathers). With `peer_bytes` and `network_bytes` they are `moved_bytes`.
    #[serde(default)]
    pub(crate) host_staged_bytes: u64,
    /// How each ordered pair of partitions moves bytes, chosen when the
    /// logical device opened, with what moved over it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) links: Vec<DeviceSpanLinkMetadata>,
    /// The device-to-device copies the partitions enqueued and the dependency
    /// latency measured around them; absent when there were none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peer: Option<DevicePeerCopyMetadata>,
    /// Every cross-partition sync, totalled per kind.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) syncs: Vec<DeviceSpanSyncMetadata>,
    /// The planner audit: one row per entry and sync kind the dispatcher
    /// classified as avoidable, with that kind's counters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) avoidable: Vec<DeviceSpanAvoidableMetadata>,
    /// Replication/slab byte budgets and live placement totals, plus each partition's peak.
    /// These are allocation observations, not completed-launch evidence. Absent on a logical
    /// device that does not report per-partition allocation accounting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) capacity: Option<DeviceSpanCapacityMetadata>,
    /// How every live logical buffer was held, by logical buffer id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) placement: Vec<DeviceSpanPlacementMetadata>,
    /// Per-launched-entry runtime accounting, in the order supplied by the runtime.
    pub(crate) entries: Vec<DeviceSpanEntryMetadata>,
}

/// Partition byte budgets and observed placement totals (`device.runtime.span.capacity`).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSpanCapacityMetadata {
    /// The sum of the partition budgets: the bound on a working set of slabs.
    pub(crate) sum_budget: u64,
    /// The smallest partition budget: the bound on any one replica.
    pub(crate) min_budget: u64,
    /// Logical bytes of the live buffers held as replicas.
    pub(crate) replicated_bytes: u64,
    /// Logical bytes of the live buffers held as slabs (halos not counted).
    pub(crate) slab_bytes: u64,
    /// Each partition's peak allocated bytes, in partition order.
    pub(crate) peak_per_partition: Vec<u64>,
}

/// How one logical buffer was held (`device.runtime.span.placement[]`):
/// `layout` is `replica` or `slab`; a slab has its cut `axis` and `align`
/// (rows per alignment unit); `shares` are the bytes each partition owns, in
/// partition order; `forced_by` names the binding that kept a slab-eligible
/// buffer a replica.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSpanPlacementMetadata {
    /// Logical buffer identifier scoped to the reporting session, not a device pointer.
    pub(crate) buffer: u64,
    /// Logical buffer length in bytes, before replication or halo overhead.
    pub(crate) bytes: u64,
    /// Stable layout spelling: `replica` or `slab`.
    pub(crate) layout: String,
    /// Cut axis for a slab; `None` for a replica or an older row without this detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) axis: Option<u32>,
    /// Rows per slab alignment unit; `None` when no slab alignment is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) align: Option<u64>,
    /// Owned bytes per partition, in partition order; a replica repeats the whole length.
    pub(crate) shares: Vec<u64>,
    /// Requested margin bytes on each side of a slab share; defaults to zero and omits zero.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) halo_bytes: u64,
    /// Optional binding name that forced replication; absence does not establish slab eligibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) forced_by: Option<String>,
}

/// How bytes move from partition `from` to partition `to` (`peer`,
/// `same-device` or `host-staged`), and what moved.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSpanLinkMetadata {
    /// Source partition index for this ordered transport pair.
    pub(crate) from: u32,
    /// Destination partition index for this ordered transport pair.
    pub(crate) to: u32,
    /// Transport spelling: `peer`, `same-device`, or `host-staged`.
    pub(crate) class: String,
    /// Transport calls recorded for this ordered pair.
    pub(crate) transfers: u64,
    /// Bytes moved over this ordered pair.
    pub(crate) bytes: u64,
}

/// Device-to-device copies and their dependency latency. A copy is ordered on
/// the devices by events, so its latency is the consumer stream's time from
/// reaching the dependency to holding the bytes (the stall on the producer
/// plus the copy), measured for `timed` of the `copies`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DevicePeerCopyMetadata {
    /// Device-to-device copies enqueued by the underlying runtimes.
    pub(crate) copies: u64,
    /// Bytes moved by those copies, including copies without timing samples.
    pub(crate) bytes: u64,
    /// Copies for which dependency latency was measured; may be smaller than `copies`.
    pub(crate) timed: u64,
    /// Sum of measured consumer dependency latencies in microseconds, not nanoseconds.
    pub(crate) dependency_us: u64,
    /// Largest measured dependency latency in microseconds; zero without samples.
    pub(crate) max_dependency_us: u64,
}

/// The cross-partition syncs of one kind. `count` is transport calls for a
/// byte-moving kind and waits for `host-wait-all`; `peer_bytes` is the part
/// of `bytes` that moved device to device. `blocked_ns` is the host wall time
/// spent in them: for a host-staged pair that includes the copy; for a
/// device-to-device pair it is only the host's time enqueueing copies and
/// events, and the dependency's own latency is `span.peer`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSpanSyncMetadata {
    /// Stable synchronization-kind spelling supplied by the runtime.
    pub(crate) kind: String,
    /// Transport calls for byte-moving kinds; wait calls for `host-wait-all`.
    pub(crate) count: u64,
    /// Bytes moved across partitions, or zero for a pure wait.
    pub(crate) bytes: u64,
    /// Part of `bytes` transferred device-to-device (`Peer`/`SameDevice`); defaults to and omits zero.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) peer_bytes: u64,
    /// Part of `bytes` transferred between cluster workers (`ClusterPeer`); defaults to and omits zero.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) network_bytes: u64,
    /// Host wall nanoseconds inside synchronization, not device dependency latency.
    pub(crate) blocked_ns: u64,
}

/// Omit zero-valued optional counters without making them required in older artifacts.
fn is_zero(value: &u64) -> bool {
    *value == 0
}

impl DeviceSpanSyncMetadata {
    /// Copy one runtime synchronization row, owning its kind spelling without reclassifying it.
    pub(crate) fn new(
        kind: &str,
        count: u64,
        bytes: u64,
        peer_bytes: u64,
        network_bytes: u64,
        blocked_ns: u64,
    ) -> Self {
        Self {
            kind: kind.to_owned(),
            count,
            bytes,
            peer_bytes,
            network_bytes,
            blocked_ns,
        }
    }
}

/// An avoidable sync: the dispatcher classified entry `entry`'s syncs of
/// `kind` as `avoidable` (`unbounded-read`, `fusable-with-previous`,
/// `first-fallback`), with `detail` (the missing
/// read set, the entry it fuses into, the fallback reason) and the runtime's
/// counters for them.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSpanAvoidableMetadata {
    /// Entry whose dispatcher classification matched runtime synchronization counters.
    pub(crate) entry: String,
    /// Synchronization kind used to join classification and measurement.
    pub(crate) kind: String,
    /// Dispatcher classification spelling, not a runtime-derived optimization decision.
    pub(crate) avoidable: String,
    /// Optional classification explanation, such as a missing read set or fallback reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) detail: Option<String>,
    /// Matching per-entry transport or wait count from the runtime.
    pub(crate) count: u64,
    /// Matching per-entry synchronization bytes from the runtime.
    pub(crate) bytes: u64,
    /// Matching per-entry host synchronization wall time in nanoseconds.
    pub(crate) blocked_ns: u64,
}

/// How one entry's launches ran on a spanned logical device; `fallback`
/// names why it ran on the first partition.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceSpanEntryMetadata {
    /// Launched entry name used to join dispatcher classifications to runtime counters.
    pub(crate) entry: String,
    /// Launches of this entry divided over partitions.
    pub(crate) split_launches: u64,
    /// Launches of this entry executed whole on every partition.
    pub(crate) replicated_launches: u64,
    /// Launches of this entry run only on the first partition.
    pub(crate) first_launches: u64,
    /// Latest first-partition fallback reason; `None` when none was supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) fallback: Option<String>,
    /// Origin function source name; `entry` remains a per-build ID, not stable identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) source: Option<String>,
    /// The entry's syncs by kind.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) syncs: Vec<DeviceSpanSyncMetadata>,
}

/// GPU attribution for one runtime entry; names and row order are copied unchanged.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeviceEntryMetadata {
    /// Runtime entry name receiving GPU attribution.
    pub(crate) entry: String,
    /// Cumulative GPU launch count attributed to this entry across committed steps.
    pub(crate) launches: u64,
    /// Cumulative attributed GPU time in microseconds, unlike the top-level nanosecond timers.
    pub(crate) gpu_us: u64,
}

/// Binary build identity, without a guaranteed source revision.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct FaberMetadata {
    /// Cargo package version of the binary constructing the artifact.
    pub(crate) version: String,
    /// Optional source revision; populated from `FABER_BUILD_COMMIT` when available.
    pub(crate) commit: Option<String>,
}

/// Normalize an optional build-commit string, mapping empty/whitespace values to `None`.
pub(crate) fn build_commit_from(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// Return the source commit embedded at build time via `FABER_BUILD_COMMIT`, if non-empty.
pub(crate) fn build_commit() -> Option<String> {
    build_commit_from(option_env!("FABER_BUILD_COMMIT"))
}

/// Human-readable package identity; paths are labels, not portable persistent IDs.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PackageMetadata {
    /// Manifest package name or caller-selected fallback; discovery uses the root directory name.
    pub(crate) name: String,
    /// Entry path relative to the package root when possible, with `/` separators.
    pub(crate) entry: String,
}

/// Caller-defined wall window and exit status for the reported run.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct RunMetadata {
    /// Caller-measured elapsed wall milliseconds; not a sum of function or device times.
    pub(crate) wall_ms: u64,
    /// Intended process exit status, including failed executions; zero denotes success.
    pub(crate) exit: i32,
}

/// Interpretation metadata for the shared function and intrinsic observations.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct MeterMetadata {
    /// Measurement clock label; constructors use monotonic nanoseconds, not the timestamp clock.
    pub(crate) clock: String,
    /// Sampling method and bound for function segments and intrinsic dispatches.
    pub(crate) durations: DurationMetadata,
    /// Function self-time policy; intrinsic rows retain their inclusive leaf approximation.
    pub(crate) self_time: String,
    /// Diagnostic-only usage warning carried with the observations.
    pub(crate) note: String,
}

/// Bounded duration-sampling policy; totals and call counts are not sampled.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DurationMetadata {
    /// Duration sampling method label; constructors use `reservoir`.
    pub(crate) method: String,
    /// Maximum retained duration samples per aggregate row, currently 256.
    pub(crate) size: u32,
    /// Whether summaries claim exhaustive durations; constructors always use false.
    pub(crate) exact: bool,
}

/// Diagnostic aggregate for a module/name pair, copied from `FunctionStats`.
///
/// Percentiles and maxima summarize retained activation segments, including separate generator
/// resumes, not necessarily whole function lifetimes. Distinct function IDs may share a row.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct FunctionMetadata {
    /// Package module path joined with `::`, or `root` when no package path is known.
    pub(crate) module: String,
    /// Runner's resolved source or MIR function name; not necessarily unique across function IDs.
    pub(crate) name: String,
    /// Logical calls observed, excluding resumes of an existing generator call.
    pub(crate) calls: u64,
    /// Saturating inclusive activation-segment wall nanoseconds, including child execution.
    pub(crate) total_ns: u64,
    /// Saturating segment nanoseconds after subtracting child function segments.
    pub(crate) self_ns: u64,
    /// Nearest-rank median retained segment duration in nanoseconds; zero without samples.
    pub(crate) p50_ns: u64,
    /// Nearest-rank 95th percentile retained segment duration in nanoseconds; zero without samples.
    pub(crate) p95_ns: u64,
    /// Largest retained segment duration in nanoseconds, not necessarily the largest ever observed.
    pub(crate) max_ns: u64,
}

/// Diagnostic aggregate for an intrinsic operation/category, copied from `IntrinsicStats`.
///
/// Intrinsic self time is an inclusive approximation even for higher-order calls. It must not be
/// added to function totals as though the two sets of wall intervals were disjoint.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct IntrinsicMetadata {
    /// Nonlocalized operation/category spelling used by the runner to aggregate dispatches.
    pub(crate) name: String,
    /// Recorded dispatch count, saturating at the runner's counter limit.
    pub(crate) calls: u64,
    /// Saturating inclusive dispatch wall nanoseconds, including any nested MIR execution.
    pub(crate) total_ns: u64,
    /// Inclusive leaf approximation copied from the runner; equals `total_ns` today.
    pub(crate) self_ns: u64,
    /// Nearest-rank 95th percentile retained dispatch nanoseconds; zero without samples.
    pub(crate) p95_ns: u64,
}

/// Kernel engine and worker/partition counts for a run that dispatched kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KernelEngineMetadata {
    pub(crate) engine: String,
    pub(crate) workers: u32,
    pub(crate) partitions: u32,
}

impl RunStatsArtifact {
    /// Consume host observations and attach the current timestamp and caller-supplied run header.
    ///
    /// Rows are sorted but not merged or validated here. Device and cold-start blocks start absent;
    /// an empty observation set is allowed, including after a failed or unobserved run.
    pub(crate) fn new(
        package: PackageMetadata,
        stats: RunnerStats,
        wall_ms: u64,
        exit: i32,
    ) -> Self {
        Self::with_generated_at(package, stats, wall_ms, exit, generated_at())
    }

    /// Construct the same artifact with an explicit timestamp, useful for reproducible fixtures.
    ///
    /// The timestamp is copied verbatim, not parsed. The caller owns the wall window and exit
    /// status; no consistency check against the measured rows is performed.
    pub(crate) fn with_generated_at(
        package: PackageMetadata,
        stats: RunnerStats,
        wall_ms: u64,
        exit: i32,
        generated_at: String,
    ) -> Self {
        let mut functions = stats
            .functions
            .into_iter()
            .map(FunctionMetadata::from)
            .collect::<Vec<_>>();
        // Keep serialized order independent of the producer's aggregation order; durations remain
        // observations, so this does not make separate executions byte-for-byte reproducible.
        functions.sort_by(|left, right| {
            left.module
                .cmp(&right.module)
                .then_with(|| left.name.cmp(&right.name))
        });

        let mut intrinsics = stats
            .intrinsics
            .into_iter()
            .map(IntrinsicMetadata::from)
            .collect::<Vec<_>>();
        intrinsics.sort_by(|left, right| left.name.cmp(&right.name));

        Self {
            kind: "faber-run-stats".to_owned(),
            format_version: FORMAT_VERSION,
            generated_at,
            faber: FaberMetadata {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                commit: build_commit(),
            },
            package,
            route: ROUTE.to_owned(),
            host_engine: None,
            decline_reason: None,
            kernel_engine: None,
            workers: None,
            partitions: None,
            run: RunMetadata { wall_ms, exit },
            meter: MeterMetadata {
                clock: CLOCK.to_owned(),
                durations: DurationMetadata {
                    method: DURATION_METHOD.to_owned(),
                    size: DURATION_SIZE,
                    exact: false,
                },
                self_time: SELF_TIME.to_owned(),
                note: NOTE.to_owned(),
            },
            functions,
            intrinsics,
            device: None,
            device_step_counts: Vec::new(),
            cold_start: None,
        }
    }

    /// Attach host and kernel routing facts without changing the measured rows.
    pub(crate) fn with_engine(
        mut self,
        host_engine: impl Into<String>,
        decline_reason: Option<String>,
        kernel: Option<KernelEngineMetadata>,
    ) -> Self {
        self.host_engine = Some(host_engine.into());
        self.decline_reason = decline_reason;
        if let Some(kernel) = kernel {
            self.kernel_engine = Some(kernel.engine);
            self.workers = Some(kernel.workers);
            self.partitions = Some(kernel.partitions);
        }
        self
    }

    /// Attach or replace preparation/execution phases without changing host observations.
    pub(crate) fn with_cold_start(mut self, cold_start: ColdStartMetadata) -> Self {
        self.cold_start = Some(cold_start);
        self
    }
}

#[cfg(feature = "device-runtime")]
impl DeviceMetadata {
    /// Copy a completed or failed session receipt into the wire schema, preserving runtime order.
    ///
    /// No device calls or further timing occur. Range objects become half-open endpoint arrays;
    /// dispatcher classifications are joined only to matching per-entry synchronization rows.
    /// `host_blocked_ns` is always present, even when the receipt's value is zero.
    pub(crate) fn from_receipt(receipt: &faber_cli::package::mir::DeviceRunReceipt) -> Self {
        let runtime = &receipt.runtime;
        Self {
            admit_ns: receipt.admit_ns,
            prepare_ns: receipt.prepare_ns,
            host_compile_ns: Some(receipt.host_compile_ns),
            image_build_ns: receipt.image_build_ns,
            module_compile_ns: receipt.module_compile_ns,
            execution_ns: receipt.execution_ns,
            gpu_busy_ns: runtime.gpu_busy_ns,
            gpu_timing: receipt.gpu_timing.clone().as_str().to_owned(),
            timed_launches: runtime.timed_launch_count,
            untimed_launches: runtime.untimed_launch_count,
            gpu_timer_available: runtime.gpu_timer_available,
            gpu_sample_launch_capacity: runtime.gpu_sample_launch_capacity,
            host_encode_ns: receipt.host_encode_ns,
            launch_plan_ns: Some(receipt.launch_plan_ns),
            launch_submit_ns: Some(receipt.launch_submit_ns),
            host_blocked_ns: Some(receipt.host_blocked_ns),
            transfer_write_api_ns: receipt.transfer_write_api_ns,
            transfer_read_api_ns: receipt.transfer_read_api_ns,
            host_fresh_output_bytes: receipt.host_fresh_output_bytes,
            uploads: receipt.uploads,
            downloads: receipt.downloads,
            uploaded_bytes: receipt.uploaded_bytes,
            device_cleared_bytes: receipt.device_cleared_bytes,
            downloaded_bytes: receipt.downloaded_bytes,
            cluster: runtime
                .cluster
                .as_ref()
                .map(DeviceClusterMetadata::from_stats),
            kir: DeviceKirMetadata::from_receipt(receipt),
            stream: DeviceStreamMetadata {
                chunk_bytes: receipt.stream.chunk_bytes,
                inter_chunk_idle_ns: receipt.stream.inter_chunk_idle_ns,
                launches: receipt.stream.launches,
                chunks: receipt.stream.chunks,
                h2d_bytes: receipt.stream.h2d_bytes,
                d2h_bytes: receipt.stream.d2h_bytes,
                fallbacks: receipt
                    .stream
                    .fallbacks
                    .iter()
                    .map(|fallback| DeviceStreamFallbackMetadata {
                        entry: fallback.entry.clone(),
                        reason: fallback.reason.clone(),
                        calls: fallback.calls,
                    })
                    .collect(),
            },
            runtime: DeviceRuntimeMetadata {
                cpu_launch_count: runtime.cpu_launch_count,
                gpu_launch_count: runtime.gpu_launch_count,
                launch_count: runtime.launch_count,
                command_submit_count: runtime.command_submit_count,
                blocking_wait_count: runtime.blocking_wait_count,
                blocking_wait_ns: runtime.blocking_wait_ns,
                live_modules: runtime.live_modules,
                live_buffers: runtime.live_buffers,
                allocated_bytes: runtime.allocated_bytes,
                peak_allocated_bytes: runtime.peak_allocated_bytes,
                buffer_alloc_count: runtime.buffer_alloc_count,
                buffer_release_count: runtime.buffer_release_count,
                buffer_pool_hits: runtime.buffer_pool_hits,
                buffer_pool_buffers: runtime.buffer_pool_buffers,
                buffer_pool_bytes: runtime.buffer_pool_bytes,
                host_to_device_bytes: runtime.host_to_device_bytes,
                device_to_host_bytes: runtime.device_to_host_bytes,
                span: runtime.span.as_ref().map(|span| {
                    DeviceSpanMetadata::from_stats(span)
                        .with_avoidable(&receipt.span_avoidable)
                        .with_entry_sources(&receipt.image_entry_sources)
                }),
                cpu_partitions: runtime.cpu_partitions.as_ref().map(|coverage| {
                    DeviceCpuPartitionMetadata {
                        partitions: coverage.partitions,
                        workers: coverage.workers,
                        worker_priorities: coverage.worker_priorities.clone(),
                        memory_model: coverage.memory_model.as_str().to_owned(),
                        launch_log_bound: coverage.launch_log_bound,
                        logged_launches: coverage.logged_launches,
                        unlogged_launches: coverage.unlogged_launches,
                        entries: coverage
                            .entries
                            .iter()
                            .map(|entry| DeviceCpuEntryCoverage {
                                entry: entry.entry.clone(),
                                launches: entry.launches,
                                logged_launches: entry.logged_launches,
                                scheduled_workgroups: entry.scheduled_workgroups,
                                completed_workgroups: entry.completed_workgroups,
                                complete_launches: entry.complete_launches,
                                faulted_launches: entry.faulted_launches,
                                evaluation_ns: entry.evaluation_ns,
                            })
                            .collect(),
                        launches: coverage
                            .launches
                            .iter()
                            .map(|launch| DeviceCpuLaunchCoverage {
                                launch: launch.launch,
                                entry: launch.entry.clone(),
                                workgroups: launch.workgroups,
                                partitions: launch
                                    .partitions
                                    .iter()
                                    .map(|row| DeviceCpuLaunchPartitionCoverage {
                                        partition: row.partition,
                                        scheduled: [row.scheduled.start, row.scheduled.end],
                                        completed: [row.completed.start, row.completed.end],
                                    })
                                    .collect(),
                                complete: launch.complete,
                                faulted: launch.faulted,
                            })
                            .collect(),
                        work: Some(DeviceCpuWorkMetadata {
                            logical_calls: coverage.work.logical_calls,
                            stage_launches: coverage.work.stage_launches,
                            planned_chunks: coverage.work.planned_chunks,
                            started_chunks: coverage.work.started_chunks,
                            completed_chunks: coverage.work.completed_chunks,
                            observed_chunks: coverage.work.observed_chunks,
                            unobserved_chunks: coverage.work.unobserved_chunks,
                            evaluator_invocations: coverage.work.evaluator_invocations,
                            native_evaluations: coverage.work.native_evaluations,
                            idle_chunks: coverage.work.idle_chunks,
                            submissions: coverage.work.submissions,
                            queue_residence_ns: coverage.work.queue_residence_ns,
                            pool_wall_ns: coverage.work.pool_wall_ns,
                            runtime_binding_decode_ns: coverage.work.runtime_binding_decode_ns,
                            binding_decode_ns: coverage.work.binding_decode_ns,
                            workspace_setup_ns: coverage.work.workspace_setup_ns,
                            evaluation_ns: coverage.work.evaluation_ns,
                            write_encode_ns: coverage.work.write_encode_ns,
                            validation_writeback_ns: coverage.work.validation_writeback_ns,
                        }),
                    }
                }),
                gpu_steps: runtime
                    .gpu_steps
                    .iter()
                    .map(|step| DeviceGpuStepMetadata {
                        launches: step.launches,
                        timed_launches: step.timed_launches,
                        gpu_busy_ns: step.gpu_busy_ns,
                        wall_ns: step.wall_ns,
                        idle_ns: step.idle_ns,
                    })
                    .collect(),
            },
            entries: runtime
                .entry_gpu
                .iter()
                .map(|entry| DeviceEntryMetadata {
                    entry: entry.entry.clone(),
                    launches: entry.launches,
                    gpu_us: entry.gpu_us,
                })
                .collect(),
        }
    }
}

#[cfg(feature = "device-runtime")]
impl DeviceSpanMetadata {
    /// Copy spanning-runtime counters and placement without querying devices or sorting rows.
    ///
    /// Peer detail is absent when no copies occurred, including when other span traffic exists.
    /// Avoidable classifications start empty and can be attached with `with_avoidable`.
    pub(crate) fn from_stats(span: &radix_device_core::runtime::SpanStats) -> Self {
        Self {
            partitions: span.partitions,
            moved_bytes: span.moved_bytes,
            transfers: span.transfers,
            replica_write_bytes: span.replica_write_bytes,
            split_launches: span.split_launches,
            replicated_launches: span.replicated_launches,
            first_launches: span.first_launches,
            peer_bytes: span.peer_bytes,
            network_bytes: span.cluster_peer_bytes,
            host_staged_bytes: span.host_staged_bytes,
            links: span
                .links
                .iter()
                .map(|link| DeviceSpanLinkMetadata {
                    from: link.from,
                    to: link.to,
                    class: link.class.as_str().to_owned(),
                    transfers: link.transfers,
                    bytes: link.bytes,
                })
                .collect(),
            peer: (span.peer.copies != 0).then(|| DevicePeerCopyMetadata {
                copies: span.peer.copies,
                bytes: span.peer.bytes,
                timed: span.peer.timed,
                dependency_us: span.peer.dependency_us,
                max_dependency_us: span.peer.max_dependency_us,
            }),
            syncs: span
                .syncs
                .iter()
                .map(|sync| {
                    DeviceSpanSyncMetadata::new(
                        sync.kind.as_str(),
                        sync.count,
                        sync.bytes,
                        sync.peer_bytes,
                        sync.cluster_peer_bytes,
                        sync.blocked_ns,
                    )
                })
                .collect(),
            avoidable: Vec::new(),
            capacity: span
                .capacity
                .as_ref()
                .map(|capacity| DeviceSpanCapacityMetadata {
                    sum_budget: capacity.sum_budget,
                    min_budget: capacity.min_budget,
                    replicated_bytes: capacity.replicated_bytes,
                    slab_bytes: capacity.slab_bytes,
                    peak_per_partition: capacity.peak_per_partition.clone(),
                }),
            placement: span
                .placement
                .iter()
                .map(|row| DeviceSpanPlacementMetadata {
                    buffer: row.buffer,
                    bytes: row.bytes,
                    layout: row.layout.as_str().to_owned(),
                    axis: row.axis,
                    align: row.align_rows,
                    shares: row.shares.clone(),
                    halo_bytes: row.halo_bytes,
                    forced_by: row.forced_by.clone(),
                })
                .collect(),
            entries: span
                .entries
                .iter()
                .map(|entry| DeviceSpanEntryMetadata {
                    entry: entry.entry.clone(),
                    split_launches: entry.split_launches,
                    replicated_launches: entry.replicated_launches,
                    first_launches: entry.first_launches,
                    fallback: entry.fallback.map(|reason| reason.as_str().to_owned()),
                    source: None,
                    syncs: entry
                        .syncs
                        .iter()
                        .map(|sync| {
                            DeviceSpanSyncMetadata::new(
                                sync.kind.as_str(),
                                sync.count,
                                sync.bytes,
                                sync.peer_bytes,
                                sync.cluster_peer_bytes,
                                sync.blocked_ns,
                            )
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    /// Append dispatcher classifications that have matching per-entry synchronization counters.
    ///
    /// The first matching entry and first matching kind supply the counters, even if they are zero;
    /// unmatched classifications produce no row. New rows follow classification order. Existing
    /// rows are retained, so repeated calls or duplicate classifications append duplicates instead
    /// of merging. The join reports observations, not a measured benefit from avoiding those syncs.
    pub(crate) fn with_avoidable(
        mut self,
        classes: &[faber_cli::package::mir::SpanAvoidable],
    ) -> Self {
        // Classification alone is not runtime evidence. Join against per-entry counters rather
        // than attributing whole-session synchronization totals to every classified entry.
        for class in classes {
            let kind = class.kind;
            let counters = self
                .entries
                .iter()
                .find(|entry| entry.entry == class.entry)
                .and_then(|entry| entry.syncs.iter().find(|sync| sync.kind == kind));
            if let Some(sync) = counters {
                self.avoidable.push(DeviceSpanAvoidableMetadata {
                    entry: class.entry.clone(),
                    kind: kind.to_owned(),
                    avoidable: class.avoidable.to_owned(),
                    detail: class.detail.clone(),
                    count: sync.count,
                    bytes: sync.bytes,
                    blocked_ns: sync.blocked_ns,
                });
            }
        }
        self
    }

    /// Join each span entry to its origin function's source name.
    ///
    /// The entry spelling is a per-build ID; this row carries the stable attribution a caller
    /// can match against source. Unmatched entries keep no source rather than inferring one.
    pub(crate) fn with_entry_sources(
        mut self,
        sources: &std::collections::BTreeMap<String, String>,
    ) -> Self {
        for entry in &mut self.entries {
            if let Some(source) = sources.get(&entry.entry) {
                entry.source = Some(source.clone());
            }
        }
        self
    }
}

impl From<FunctionStats> for FunctionMetadata {
    /// Move the runner's aggregate into the schema without resampling or renaming it.
    fn from(stats: FunctionStats) -> Self {
        Self {
            module: stats.module,
            name: stats.name,
            calls: stats.calls,
            total_ns: stats.total_ns,
            self_ns: stats.self_ns,
            p50_ns: stats.p50_ns,
            p95_ns: stats.p95_ns,
            max_ns: stats.max_ns,
        }
    }
}

impl From<IntrinsicStats> for IntrinsicMetadata {
    /// Preserve inclusive intrinsic accounting, including its self-time approximation.
    fn from(stats: IntrinsicStats) -> Self {
        Self {
            name: stats.name,
            calls: stats.calls,
            total_ns: stats.total_ns,
            self_ns: stats.self_ns,
            p95_ns: stats.p95_ns,
        }
    }
}

/// Discover the package label and normalized entry path used in an artifact header.
///
/// Manifest-backed inputs use the declared package name; other inputs use the root directory
/// basename, falling back to `package` for a missing or non-UTF-8 basename. Entry paths are made
/// root-relative when possible and otherwise retained, using lossy UTF-8 and `/` separators.
///
/// # Errors
///
/// Returns the discovery or manifest-reading diagnostic. This performs filesystem reads but does
/// not print diagnostics or decide the caller's exit policy.
pub(crate) fn package_metadata(
    input: &Path,
) -> Result<PackageMetadata, Box<radix::module::diagnostics::Diagnostic>> {
    let spec = faber_cli::package::discover_package(input)?;
    let name = if spec.manifest_backed {
        let manifest = faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))?;
        manifest.package.name
    } else {
        spec.package_root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("package")
            .to_owned()
    };
    let entry = spec
        .entry
        .strip_prefix(&spec.package_root)
        .unwrap_or(&spec.entry)
        .to_string_lossy()
        .replace('\\', "/");
    Ok(PackageMetadata { name, entry })
}

/// Serialize exactly one compact JSON object without framing or a trailing newline.
///
/// # Errors
///
/// Serialization failures become `InvalidData` I/O errors retaining the `serde_json::Error` as
/// their inner cause, so `exit_for_emit_error` can distinguish them from sink failures.
pub(crate) fn encode(artifact: &RunStatsArtifact) -> io::Result<String> {
    serde_json::to_string(artifact)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// Exit for a statistics emission failure: `exit_status::SOFTWARE` when the
/// artifact could not be serialized (`encode` marks that with a
/// `serde_json::Error`), `exit_status::CANT_CREATE` when the file or stdout
/// could not be written. `what` is a caller-supplied human-readable artifact label. Classification
/// uses the error's immediate inner type, not just `ErrorKind::InvalidData`; errors from other
/// producers must preserve the `serde_json::Error` wrapper to be classified as serialization.
///
/// # Panics
///
/// Printing the diagnostic can panic if stderr cannot be written, before process termination.
pub(crate) fn exit_for_emit_error(what: &str, error: &io::Error) -> ! {
    eprintln!("error: could not write {what}: {error}");
    let serialization = error
        .get_ref()
        .is_some_and(|inner| inner.is::<serde_json::Error>());
    std::process::exit(if serialization {
        faber_cli::exit_status::SOFTWARE
    } else {
        faber_cli::exit_status::CANT_CREATE
    });
}

/// Emit the requested file artifact and/or framed stdout artifact.
///
/// The file is written first so a file-only failure cannot leave a misleading
/// stdout marker behind. `None` disables the file sink and `stdout=false` disables framing;
/// with neither sink enabled, the artifact is still serialized. Callers gate this helper so an
/// unrequested artifact never changes program output.
///
/// # Errors
///
/// Returns serialization, file-write, stdout-write, or flush errors. Earlier writes are not
/// rolled back if a later sink fails; parent directories are not created.
pub(crate) fn emit(
    artifact: &RunStatsArtifact,
    stdout: bool,
    stats_file: Option<&PathBuf>,
) -> io::Result<()> {
    emit_framed(STATS_MARKER, &encode(artifact)?, stdout, stats_file)
}

/// Write pre-encoded JSON to the optional file, then optionally frame it on stdout.
///
/// The file is created/truncated without a newline. Stdout receives `marker`, a newline, `json`,
/// and a final newline, then is flushed. Neither argument is escaped or checked for valid JSON;
/// callers must supply a single compact object and a single-line marker. With no sinks this is
/// a no-op. A file failure prevents any stdout marker, but writes are not atomic or rolled back.
///
/// # Errors
///
/// Returns the first file, stdout, or flush I/O error, potentially after a partial write.
pub(crate) fn emit_framed(
    marker: &str,
    json: &str,
    stdout: bool,
    stats_file: Option<&PathBuf>,
) -> io::Result<()> {
    if let Some(path) = stats_file {
        fs::write(path, json.as_bytes())?;
    }
    if stdout {
        let mut output = io::stdout().lock();
        write!(output, "{marker}\n{json}\n")?;
        output.flush()?;
    }
    Ok(())
}

/// Format the current system time as UTC with whole seconds and no fractional component.
///
/// A clock before the Unix epoch yields `unknown-time`. Seconds beyond `i64` saturate before
/// calendar conversion; large years are not truncated to four digits. This is metadata time,
/// independent of the monotonic clock used to measure execution durations.
pub(crate) fn generated_at() -> String {
    let Ok(elapsed) = SystemTime::now().duration_since(UNIX_EPOCH) else {
        return "unknown-time".to_owned();
    };
    let seconds = i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX);
    let days = seconds.div_euclid(86_400);
    let day_seconds = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_date(days);
    let hour = day_seconds / 3_600;
    let minute = day_seconds / 60 % 60;
    let second = day_seconds % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Convert a Unix-epoch day count to a proleptic Gregorian `(year, month, day)`.
///
/// Keeping this local avoids a calendar dependency for diagnostic metadata. Callers supply days
/// derived from `i64` seconds divided by 86,400; negative days are supported.
///
/// # Panics
///
/// Arbitrary `i64` extremes outside that caller range can overflow intermediate arithmetic when
/// overflow checks are enabled. This helper does not clamp such day counts.
pub(super) fn civil_date(days_since_unix_epoch: i64) -> (i64, i64, i64) {
    // Shift the epoch to a March-based calendar so leap days fall at the end of a year. Gregorian
    // leap-year corrections then repeat in 400-year eras, each containing 146,097 days.
    let z = days_since_unix_epoch + 719_468;
    // Euclidean division already floors negative values; the correction for
    // truncating division would shift dates before the epoch by an extra era.
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096).div_euclid(365);
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let month_part = (5 * doy + 2).div_euclid(153);
    let day = doy - (153 * month_part + 2).div_euclid(5) + 1;
    let month = month_part + if month_part < 10 { 3 } else { -9 };
    let year = year + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}
