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

/// Disjoint emitter subprocess timing and invocation counts accumulated during
/// KIR session preparation.
///
/// Each duration field measures a non-overlapping phase:
/// - `input_serialize_ns`: KIR codec validation and sexp framing before spawning.
/// - `discovery_capability_ns`: plugin discovery, `capabilities` subprocess execution,
///   and tier/profile validation.
/// - `child_invoke_ns`: `emit` subprocess spawn, stdin/stdout/stderr pipe I/O, exit
///   wait, and stderr refusal parsing.
/// - `response_parse_validate_ns`: JSON response parsing, artifact entry/signature
///   validation, and `DispatchRecord` verification.
///
/// Process counts are independent: `capability_processes` counts `capabilities`
/// invocations and `emit_processes` counts `emit` invocations attempted after
/// capability validation passes. `emit_batch_sizes` maps each batch program count
/// to the number of `emit` invocations sent with that batch size, avoiding
/// per-element logging while preserving `sum(emit_batch_sizes.values()) == emit_processes`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KirEmitterMetrics {
    pub input_serialize_ns: u64,
    pub discovery_capability_ns: u64,
    pub child_invoke_ns: u64,
    pub response_parse_validate_ns: u64,
    pub capability_processes: u64,
    pub emit_processes: u64,
    pub emit_batch_sizes: std::collections::BTreeMap<u64, u64>,
    /// Total serialized request bytes sent to emitters.
    pub emit_request_bytes: u64,
    /// Serialized request bytes summed by batch program count.
    pub emit_request_bytes_by_batch_size: std::collections::BTreeMap<u64, u64>,
}

impl KirEmitterMetrics {
    /// Record one `emit` invocation with `size` KIR programs in its batch.
    pub fn record_batch_size(&mut self, size: usize) {
        let key = u64::try_from(size).unwrap_or(u64::MAX);
        *self.emit_batch_sizes.entry(key).or_default() += 1;
    }

    /// Record serialized bytes for an emit invocation with this batch size.
    pub fn record_request_bytes(&mut self, batch_size: usize, bytes: usize) {
        let size = u64::try_from(batch_size).unwrap_or(u64::MAX);
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.emit_request_bytes = self.emit_request_bytes.saturating_add(bytes);
        let total = self
            .emit_request_bytes_by_batch_size
            .entry(size)
            .or_default();
        *total = total.saturating_add(bytes);
    }

    /// Total emitter wall nanoseconds across the four disjoint emitter phases.
    #[must_use]
    pub const fn total_ns(&self) -> u64 {
        self.input_serialize_ns
            .saturating_add(self.discovery_capability_ns)
            .saturating_add(self.child_invoke_ns)
            .saturating_add(self.response_parse_validate_ns)
    }
}

/// RAII timer that adds its elapsed wall nanoseconds to a target counter on drop,
/// ensuring early returns and refusals still record their measured time.
pub(crate) struct PhaseTimer<'a> {
    target: &'a mut u64,
    started: std::time::Instant,
}

impl<'a> PhaseTimer<'a> {
    pub(crate) fn start(target: &'a mut u64) -> Self {
        Self {
            target,
            started: std::time::Instant::now(),
        }
    }
}

impl Drop for PhaseTimer<'_> {
    fn drop(&mut self) {
        let elapsed = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        *self.target = self.target.saturating_add(elapsed);
    }
}

/// Disjoint phase timings and independent work counts for the session-preparation
/// interval containing `kir_session_units` and `ModuleSink::finish` (or `finish_cpu`).
///
/// Parent interval: `total_ns`, which is disjoint from `image_build_ns`,
/// `module_compile_ns`, `host_compile_ns`, and `execution_ns`. First driver module
/// load remains separate in `cuda_driver_module_load_ns` (overlapping `execution_ns`).
///
/// Subsets (mutually disjoint, no nested duration added twice):
/// - `classification_lowering_ns`
/// - `input_serialize_ns`
/// - `discovery_capability_ns`
/// - `child_invoke_ns`
/// - `response_parse_validate_ns`
/// - `sink_finalize_ns`
/// - `residual_ns` (`total_ns` minus the sum of the six subsets above)
///
/// Absent (`None`) on `DeviceRunReceipt` when no KIR session preparation ran
/// (for example, kernel-free runs or builds without `feature = "device"`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KirSessionPrepareReceipt {
    /// Total wall time of the KIR session-preparation interval.
    pub total_ns: u64,
    /// `kir_session_units` wall time minus emitter time spent inside that call.
    /// Includes recipe classification, lowering, and (on CPU) Cranelift printing/compilation.
    pub classification_lowering_ns: u64,
    /// KIR codec validation and input serialization/framing time.
    pub input_serialize_ns: u64,
    /// Emitter discovery, `capabilities` subprocess execution, and capability validation time.
    pub discovery_capability_ns: u64,
    /// Emitter `emit` subprocess spawn, pipe I/O, wait, and stderr refusal parsing time.
    pub child_invoke_ns: u64,
    /// Emitter response JSON parsing, entry/signature validation, and `DispatchRecord` check time.
    pub response_parse_validate_ns: u64,
    /// Non-emitter wall time inside `ModuleSink::finish` or `ModuleSink::finish_cpu`.
    pub sink_finalize_ns: u64,
    /// Remaining wall time inside `total_ns` outside the six disjoint phases above.
    pub residual_ns: u64,
    /// Kernel units included in the device image build (`units.len()`).
    pub image_kernel_count: u64,
    /// Surviving KIR class programs prepared in `kir_units.units`.
    pub prepared_class_programs: u64,
    /// Distinct `batch_size -> invocation_count` histogram for attempted `emit` invocations.
    pub emit_batch_sizes: std::collections::BTreeMap<u64, u64>,
    /// Independent count of emitter `capabilities` subprocess invocations.
    pub capability_processes: u64,
    /// Independent count of emitter `emit` subprocess invocations attempted.
    pub emit_processes: u64,
    /// Distinct kernel entries launched during execution (`kir_launches` with `calls > 0`
    /// union `old_path` with `launches > 0`); zero prior to execution.
    pub distinct_launched_entries: u64,
}

impl KirSessionPrepareReceipt {
    /// Build a disjoint preparation summary from outer wall clocks and nested emitter snapshots.
    #[must_use]
    pub fn from_measurements(
        image_kernel_count: u64,
        prepared_class_programs: u64,
        total_ns: u64,
        units_wall_ns: u64,
        units_emitter: &KirEmitterMetrics,
        finish_wall_ns: u64,
        total_emitter: &KirEmitterMetrics,
    ) -> Self {
        let units_emitter_ns = units_emitter.total_ns();
        let total_emitter_ns = total_emitter.total_ns();
        let finish_emitter_ns = total_emitter_ns.saturating_sub(units_emitter_ns);
        let classification_lowering_ns = units_wall_ns.saturating_sub(units_emitter_ns);
        let sink_finalize_ns = finish_wall_ns.saturating_sub(finish_emitter_ns);
        let accounted = classification_lowering_ns
            .saturating_add(total_emitter.input_serialize_ns)
            .saturating_add(total_emitter.discovery_capability_ns)
            .saturating_add(total_emitter.child_invoke_ns)
            .saturating_add(total_emitter.response_parse_validate_ns)
            .saturating_add(sink_finalize_ns);
        debug_assert!(
            accounted <= total_ns,
            "KIR session preparation sub-phases ({accounted}ns) exceeded parent window ({total_ns}ns)"
        );
        debug_assert_eq!(
            total_emitter.emit_batch_sizes.values().sum::<u64>(),
            total_emitter.emit_processes,
            "emit_batch_sizes invocation counts must sum to emit_processes"
        );
        let residual_ns = total_ns.saturating_sub(accounted);
        Self {
            total_ns,
            classification_lowering_ns,
            input_serialize_ns: total_emitter.input_serialize_ns,
            discovery_capability_ns: total_emitter.discovery_capability_ns,
            child_invoke_ns: total_emitter.child_invoke_ns,
            response_parse_validate_ns: total_emitter.response_parse_validate_ns,
            sink_finalize_ns,
            residual_ns,
            image_kernel_count,
            prepared_class_programs,
            emit_batch_sizes: total_emitter.emit_batch_sizes.clone(),
            capability_processes: total_emitter.capability_processes,
            emit_processes: total_emitter.emit_processes,
            distinct_launched_entries: 0,
        }
    }

    /// Return a copy with `distinct_launched_entries` populated from execution launch records.
    #[must_use]
    pub fn with_launched_entries(
        mut self,
        kir_launches: &[KirLaunch],
        old_path: &[OldPathLaunch],
    ) -> Self {
        self.distinct_launched_entries = distinct_launched_entry_count(kir_launches, old_path);
        self
    }
}

/// Count distinct kernel entries that actually launched during execution
/// (`kir_launches` with `calls > 0` union `old_path` with `launches > 0`).
#[must_use]
pub fn distinct_launched_entry_count(
    kir_launches: &[KirLaunch],
    old_path: &[OldPathLaunch],
) -> u64 {
    let mut entries = std::collections::BTreeSet::new();
    for row in kir_launches {
        if row.calls > 0 {
            entries.insert(row.entry.as_str());
        }
    }
    for row in old_path {
        if row.launches > 0 {
            entries.insert(row.entry.as_str());
        }
    }
    u64::try_from(entries.len()).unwrap_or(u64::MAX)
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
    /// Disjoint KIR session-preparation timings and process/program counts;
    /// `None` when no KIR session preparation ran or this binary lacks device support.
    pub kir_prepare: Option<KirSessionPrepareReceipt>,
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
