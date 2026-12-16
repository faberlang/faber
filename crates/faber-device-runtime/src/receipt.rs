//! Owned device-run measurement receipts, transfer/streaming counters, and KIR launch records.

/// Coverage of runtime-reported launch durations, not a CPU wall-clock measurement.
///
/// Derived from timed/untimed launch counters; a run with no timed launches is `Unavailable`,
/// including a run with no launches at all. This is measurement availability, not device support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceGpuTiming {
    /// At least one timed launch and no untimed launches were reported.
    PerLaunch,
    /// Both timed and untimed launches were reported.
    Partial,
    /// No timed launch was reported, possibly because no launch occurred.
    Unavailable,
}

impl DeviceGpuTiming {
    /// Return the stable stats spelling: `per-launch`, `partial`, or `unavailable`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerLaunch => "per-launch",
            Self::Partial => "partial",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Chunked-streaming counters attached to one device run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamReceipt {
    /// Physical streaming chunks issued.
    pub launches: u64,
    /// Logical chunks selected by the streaming planner.
    pub chunks: u64,
    /// Bytes uploaded for streaming inputs.
    pub h2d_bytes: u64,
    /// Bytes downloaded for streaming outputs.
    pub d2h_bytes: u64,
    /// Largest lane byte count per chunk across streamed calls.
    pub chunk_bytes: u64,
    /// Total inter-chunk idle, absent if any call was untimed.
    pub inter_chunk_idle_ns: Option<u64>,
    /// Stable per-entry fallback classifications.
    pub fallbacks: Vec<StreamFallbackReceipt>,
}

/// Aggregated fallback reason for one entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamFallbackReceipt {
    /// Device image entry.
    pub entry: String,
    /// Stable fallback identifier.
    pub reason: String,
    /// Calls rejected for this reason.
    pub calls: u64,
}

/// Kernel calls that ran an older body instead of a KIR class program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OldPathLaunch {
    /// The kernel's entry.
    pub entry: String,
    /// The device class the calls ran on.
    pub target: String,
    /// Why the launch was not KIR's.
    pub reason: String,
    /// How many calls launched an older body.
    pub calls: u64,
    /// The session launches those calls made (a call can launch several stages or none).
    pub launches: u64,
    /// Refusal class when KIR declined the entry.
    pub class: Option<crate::device::DeviceRefusalClass>,
}

/// Calls of one kernel that KIR launched through one class program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirLaunch {
    /// The kernel's entry.
    pub entry: String,
    /// The class program the calls selected.
    pub class: String,
    /// The KIR target the program was printed for.
    pub target: String,
    /// How many calls launched it.
    pub calls: u64,
}

/// A row kernel in a form KIR does not lower yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirNotYet {
    /// The kernel's entry.
    pub entry: String,
    /// The form, by name.
    pub form: String,
    /// The KIR refusal class.
    pub class: crate::device::DeviceRefusalClass,
}

/// One audit explanation of avoidable synchronization for an emitted kernel entry.
///
/// These are dispatcher classifications, not measured sync events or a guarantee that a suggested
/// optimization is implemented. Entry spellings may differ from source function names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanAvoidable {
    /// Emitted entry symbol used by the dispatcher audit.
    pub entry: String,
    /// Sync-category spelling, such as `own-write-gather`, `partials-all-gather`,
    /// `first-broadcast`, or `relayout`.
    pub kind: &'static str,
    /// Reason spelling, such as `unbounded-read`, `fusable-with-previous`, `first-fallback`,
    /// `whole-read-of-slab-candidate`, `layout-conflict`, or `output-gather-for-next-reader`.
    pub avoidable: &'static str,
    /// Class-specific explanation or related entry/binding names. Current dispatcher classes
    /// all supply `Some`; `None` on a constructed row means no additional detail was supplied.
    pub detail: Option<String>,
}

/// Owned snapshot of device-run wall clocks, session counters, and transfer traffic.
///
/// All `_ns` fields are nanoseconds; counts and byte totals are cumulative for this session.
/// Preparation includes CLI binding/revalidation, and execution includes host interpretation and
/// final device delivery, not just GPU work. Values describe a completed or partially failed run;
/// the carrier itself performs no validation. Zero can mean no measured activity or an interval
/// below the clock's resolution, not necessarily an unavailable measurement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceRunReceipt {
    /// Recognized step function IDs, names and fresh invocation counts.
    pub step_counts: Vec<(u32, String, u64)>,
    /// Host JIT code emission/compilation time, or zero on the interpreted host route.
    pub host_compile_ns: u64,
    /// Time spent opening and admitting the device session, in nanoseconds.
    pub admit_ns: u64,
    /// Wall time preparing the analyzed, lowered, argument-bound package, in nanoseconds;
    /// includes binding and revalidation before device-image construction.
    pub prepare_ns: u64,
    /// Package semantic-analysis time, or zero when not supplied by a source preparation receipt.
    pub package_analysis_ns: u64,
    /// Qualification/linking/MIR-lowering/validation time, or zero when unavailable.
    pub mir_lowering_ns: u64,
    /// Exclusive source-kernel construction windows within the final successful image build.
    pub image_kernel_construction_ns: std::collections::BTreeMap<String, u64>,
    /// Each retained image entry's origin function source name; entries are per-build IDs.
    pub image_entry_sources: std::collections::BTreeMap<String, String>,
    /// Time spent building the per-kernel device image, in nanoseconds.
    pub image_build_ns: u64,
    /// Emitted device-image kernel-unit count.
    pub image_kernel_count: u64,
    /// Amortized image build per emitted kernel unit, with shared work included.
    pub image_build_ns_per_kernel: u64,
    /// Backend artifact emission time inside image building.
    pub image_emission_ns: u64,
    /// PTX compilation time inside image building; zero outside CUDA.
    pub image_ptx_compile_ns: u64,
    /// Metal source-to-library compilation wall time; zero on other backends.
    pub metal_library_compile_ns: u64,
    /// Metal compute-pipeline creation wall time; zero on other backends.
    pub metal_pipeline_compile_ns: u64,
    /// Wall time constructing the dispatcher and compiling its session modules, in nanoseconds;
    /// includes resource-layout preparation immediately before dispatcher construction.
    pub module_compile_ns: u64,
    /// The session window: host interpretation of the entry plus device
    /// execution, in nanoseconds. Not GPU time; the dispatcher's
    /// `RuntimeStats::gpu_busy_ns` is the device-only figure.
    pub execution_ns: u64,
    /// Session-reported runtime counters; GPU duration coverage is given by `gpu_timing`.
    pub runtime: radix_device_core::runtime::RuntimeStats,
    /// Host-to-device buffer writes (first uploads and re-uploads).
    pub uploads: u64,
    /// Device-to-host range reads.
    pub downloads: u64,
    /// Bytes host-to-device across every upload.
    pub uploaded_bytes: u64,
    /// Bytes of first-use buffers the device cleared itself (a fresh zero
    /// tensor); never sent, so not in `uploads` or `uploaded_bytes`.
    pub device_cleared_bytes: u64,
    /// Bytes device-to-host across every read.
    pub downloaded_bytes: u64,
    /// Host time spent encoding launches, in nanoseconds, excluding
    /// `host_blocked_ns`.
    pub host_encode_ns: u64,
    /// Pure launch-entry selection and geometry/stage derivation; a subset of host encode time,
    /// excluding buffer staging, session calls, execution and readback.
    pub launch_plan_ns: u64,
    /// Host time in session launch calls, excluding reported waits; a subset of host encode time.
    pub launch_submit_ns: u64,
    /// Host time blocked in commit-and-wait calls inside the launch-encode
    /// window, in nanoseconds; GPU wait, not host work. A subset of
    /// `runtime.blocking_wait_ns`.
    pub host_blocked_ns: u64,
    /// Host wall nanoseconds inside tensor-upload `DeviceSession::write` calls.
    /// Excludes host encoding/staging outside the session call and does not include allocation.
    pub transfer_write_api_ns: u64,
    /// Host wall nanoseconds the session's runtime spent inside driver module
    /// loads (CUDA `cuModuleLoadDataEx` JIT plus entry resolution). Cumulative
    /// over the run; includes lazily compiled KIR class modules, so it can
    /// overlap `execution_ns`. A module-cache hit adds nothing.
    pub cuda_driver_module_load_ns: u64,
    /// Host wall nanoseconds inside the first-use device-upload calls (every
    /// fresh buffer sent once, inputs included). A subset of
    /// `transfer_write_api_ns`; stale re-uploads are excluded.
    pub model_upload_ns: u64,
    /// Device bytes sent by first-use uploads only, inputs included. A subset
    /// of `uploaded_bytes`; stale re-uploads and relayout re-sends are excluded.
    pub model_bytes_uploaded: u64,
    /// Host wall nanoseconds inside tensor-readback `DeviceSession::read` calls.
    /// Includes any synchronization performed by the read call; it overlaps runtime wait time.
    pub transfer_read_api_ns: u64,
    /// Cumulative host bytes fresh kernel-output twins materialized during
    /// the run: a launch allocates no host array for its output, and the
    /// first host read that needs real bytes materializes the twin once.
    pub host_fresh_output_bytes: u64,
    /// Availability of launch durations, derived from `runtime`'s timed/untimed counters.
    pub gpu_timing: DeviceGpuTiming,
    /// Audit classifications for avoidable cross-partition synchronization, not event counts.
    /// Empty means no audit rows were recorded, including unspanned runs; counters live in
    /// `runtime.span`.
    pub span_avoidable: Vec<SpanAvoidable>,
    /// The calls KIR launched, by entry and class program: the evidence a
    /// kernel ran from its KIR program, not an older body.
    pub kir_launches: Vec<KirLaunch>,
    /// The row kernels KIR does not lower yet, which ran their existing body.
    pub kir_not_yet: Vec<KirNotYet>,
    /// Session launches the stages of KIR calls made (a call launches one per stage).
    pub kir_stage_launches: u64,
    /// The kernel calls whose launch was not KIR's, by entry and reason.
    pub old_path: Vec<OldPathLaunch>,
    /// Chunked-streaming work and admission/fallback audit counters.
    pub stream: StreamReceipt,
}

/// The KIR launch rows of a dispatcher receipt.
pub fn kir_launches(receipt: &crate::device::DispatcherReceipt) -> Vec<KirLaunch> {
    receipt
        .kir_launches
        .iter()
        .map(|(entry, class, target, calls)| KirLaunch {
            entry: entry.clone(),
            class: class.clone(),
            target: target.clone(),
            calls: *calls,
        })
        .collect()
}

/// The old-path launch rows of a dispatcher receipt.
pub fn old_path(receipt: &crate::device::DispatcherReceipt) -> Vec<OldPathLaunch> {
    receipt
        .old_path
        .iter()
        .map(
            |(entry, target, reason, calls, launches, class)| OldPathLaunch {
                entry: entry.clone(),
                target: target.clone(),
                reason: reason.clone(),
                calls: *calls,
                launches: *launches,
                class: *class,
            },
        )
        .collect()
}

/// The not-yet-lowered row kernels of a dispatcher receipt.
pub fn kir_not_yet(receipt: &crate::device::DispatcherReceipt) -> Vec<KirNotYet> {
    receipt
        .kir_not_yet
        .iter()
        .map(|(entry, form, class)| KirNotYet {
            entry: entry.clone(),
            form: form.clone(),
            class: *class,
        })
        .collect()
}
