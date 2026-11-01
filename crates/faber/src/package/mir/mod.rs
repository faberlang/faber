//! Product adapters for package-MIR preparation, portable device payloads, and execution.
//!
//! `radix::program::mir` owns package analysis, linking, arena/identity remapping, lowering,
//! validation, CLI binding, and image codecs. This module injects Faber's library, target,
//! manifest, and version policy through `faber_mir_seams`, then lends coherent lowering
//! results to consumers. A `LoweredMirUnit` and its validation context, interner, companions,
//! and device metadata belong together; numeric identities cannot be mixed across runs.
//!
//! With `runner`, preparation adapters read package sources and manifests but do not execute
//! programs. With `device-runtime` as well, image construction and device-session routes
//! are available. The device-section seam returns no payload without that feature. Payload
//! construction is separate from execution: session routes need no `[device]` table and
//! run an argument-bound validated entry while dispatching kernel calls through a session.
//!
//! Explicit session runs admit before preparation; conditional CPU/auto routes prepare first
//! to ask whether compute kernels exist. Admission, lowering, image, and runner failures
//! become diagnostics; an unavailable requested device is not replaced by reference execution.
//! Conditional routes may return no device result after a failed preparation/probe so their
//! caller can try the reference route. Runtime outcomes can retain partial measurements.
//!
//! Effects include filesystem reads, backend-tool invocation during image construction,
//! device discovery/compilation/transfers, CPU lane-image registration, stderr discovery
//! receipts, and effects supplied by the caller's runner host (including process exit).
//! The program entry itself runs in-process. `cpu_proba` adapts this setup for isolated test
//! cases; `radix::program::mir` owns the subsequent portable-image and ordinary runner routes.
#![allow(dead_code)] // Binary and library targets exercise different package runner surfaces.

/// Per-case CPU session setup and full-lowering callbacks for package tests.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub mod cpu_proba;
#[cfg(feature = "runner")]
mod manifest;

#[cfg(test)]
#[path = "mir_test.rs"]
mod tests;

#[cfg(all(
    test,
    feature = "runner",
    feature = "device-runtime",
    target_os = "macos"
))]
#[path = "auto_device_test.rs"]
mod auto_device_tests;

#[cfg(feature = "runner")]
use radix::module::diagnostics::Diagnostic;
#[cfg(feature = "runner")]
use radix::module::driver::Config;
#[cfg(feature = "runner")]
use std::path::Path;

#[cfg(feature = "device-runtime")]
use radix::program::mir::DeviceSelection;
#[cfg(feature = "runner")]
use radix::program::mir::mir_diag;

/// Convert a phase's wall duration to the receipt's nanosecond counter.
/// `None` indicates overflow, which callers report rather than truncate or wrap.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
fn elapsed_nanoseconds(duration: std::time::Duration) -> Option<u64> {
    u64::try_from(duration.as_nanos()).ok()
}

/// Construct the product policy callbacks consumed by `radix::program::mir`.
///
/// Supplies analysis/library resolution, interpreted-target policy, strict device-manifest
/// projection, device-section construction, and this product's compiled package version.
/// Constructing the bundle has no I/O or execution effects; invoking its callbacks can read
/// package configuration and build device artifacts. The compiler package layer receives
/// those policies explicitly rather than depending on the product crate.
#[cfg(feature = "runner")]
pub fn faber_mir_seams() -> radix::program::mir::MirSeams {
    radix::program::mir::MirSeams {
        analysis: super::faber_analysis_seams(),
        executed_lane_target: super::executed_lane_analysis_target,
        library_cache_for_config: super::library_cache_with_config,
        device_config_for_input: manifest::manifest_device_config,
        device_section_builder,
        toolchain_version: env!("CARGO_PKG_VERSION"),
    }
}

/// Build the optional FMIR device payload from one prepared/lowered package pair.
///
/// Requires matching identities and companion metadata. `Ok(None)` means the manifest
/// projection did not opt in, or the constructor found no device program. A nonempty result
/// carries checked device-program metadata, resolved host inputs, selection, and backend
/// artifacts; constructing those artifacts can invoke backend tools.
///
/// # Errors
/// Propagates device-program/artifact diagnostics and refuses step declarations on
/// nonrepeating programs, Metal-ineligible kernels, and missing external inputs.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
fn device_section_builder(
    prepared: &radix::program::mir::PreparedPackageMir<'_>,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    // Manifest opt-in controls persisted payload construction, not in-process session
    // execution. Do not infer it merely from the presence of compute functions.
    if !prepared.device_declared {
        return Ok(None);
    }
    // Pass the effective declaration to the constructor before encoding so the source
    // loop bound and the persisted step count cannot silently disagree.
    let declared_steps = prepared
        .device_steps
        .unwrap_or(super::device::DEFAULT_TRAINING_STEPS);
    let Some((program, semantics, step_count)) =
        super::device::device_program_for_lowered_with_metadata(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            declared_steps,
            &lowered.device_function_metadata,
        )
        .map_err(|mut diagnostics| {
            super::device::attach_dependency_cycle_locations(
                &mut diagnostics,
                &prepared.entry_path,
            );
            diagnostics
        })?
    else {
        // No program was constructed. Leave route admission to the consumer rather
        // than manufacturing an empty device payload that looks executable.
        return Ok(None);
    };
    // A step count on a single-run program would be silently lost in the image unless
    // rejected here, after the constructor has determined the program lifetime.
    if prepared.device_steps.is_some()
        && program.lifetime != radix_mir::device_program::DeviceProgramLifetime::RepeatingStep
    {
        return Err(vec![crate::package_diagnostic_error(
            "faber.toml device.steps applies only to a training-loop package; this package's device program is not a RepeatingStep training program",
        )
        .with_file(diagnostic_path.display().to_string())
        .with_arg("issue", "package_device_steps_not_repeating")]);
    }
    // The Metal artifact is always part of the section, so a kernel Metal's
    // requirement row refuses stops the build by name before any emission.
    let refused = super::device::metal_refused_kernels(lowered);
    if let Some((_, reason)) = refused
        .iter()
        .find(|(id, _)| program.kernels.iter().any(|kernel| kernel.function == *id))
    {
        return Err(vec![mir_issue_diag(
            diagnostic_path,
            super::device::TARGET_REQUIREMENTS_ISSUE,
            reason.clone(),
        )]);
    }
    let device_inputs = resolve_device_inputs(prepared, lowered, &program, diagnostic_path)?;
    let selection = prepared.device_selection.unwrap_or(DeviceSelection::Auto);
    let cuda_libdevice =
        super::resolve_cuda_libdevice(diagnostic_path).map_err(|diagnostic| vec![*diagnostic])?;
    let section = super::device::device_section_for_program(
        &program,
        &semantics,
        &lowered.validated,
        &lowered.interner,
        super::device::DeviceSectionBuild {
            selection,
            inputs: &device_inputs,
            ptx_target: super::device::ptx_target_for(None),
            cuda_libdevice: cuda_libdevice.as_deref(),
            repeating_steps: step_count,
            device_function_metadata: &lowered.device_function_metadata,
        },
    )?;
    Ok(Some(section))
}

/// Copy and complete the manifest input map for a constructed device program.
///
/// Output-buffer names are treated as internally produced, regardless of kernel order.
/// The upstream-seed heuristic provisions missing scalar inputs with `1.0` when the owning
/// MIR function has any anonymous parameter. Other missing inputs are rejected only for
/// functions admitted by the storage-buffer signature check; missing functions and failed
/// signatures are skipped. Shape, length, and element-range validation do not occur here.
///
/// # Errors
/// Returns `package_device_input_missing`, naming the first checked external buffer
/// without a manifest value. The caller's input map is not mutated on success or failure.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
fn resolve_device_inputs(
    prepared: &radix::program::mir::PreparedPackageMir<'_>,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    program: &radix_mir::device_program::DeviceProgram,
    diagnostic_path: &Path,
) -> Result<std::collections::BTreeMap<String, Vec<f32>>, Vec<Diagnostic>> {
    let mut device_inputs = prepared.device_inputs.clone();
    let mut upstream_seeds: Vec<(String, Vec<f32>)> = Vec::new();
    let produced: std::collections::BTreeSet<String> = program
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
        .filter(|resource| {
            matches!(
                resource.buffer.role,
                radix_mir::device_program::BufferRole::Output
            )
        })
        .map(|resource| resource.buffer.name.clone())
        .collect();
    for kernel in &program.kernels {
        let Some(function) = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == kernel.function)
        else {
            continue;
        };
        let has_anonymous_param = function.params.iter().any(|param| param.name.is_none());
        if has_anonymous_param {
            for program_name in kernel.resources.iter().filter(|resource| {
                resource.buffer.role == radix_mir::device_program::BufferRole::Input
            }) {
                if program_name.version.element_count == 1
                    && !device_inputs.contains_key(&program_name.buffer.name)
                    && !produced.contains(&program_name.buffer.name)
                {
                    upstream_seeds.push((program_name.buffer.name.clone(), vec![1.0]));
                }
            }
        }
        if radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            function,
            lowered.validated.validation(),
            &lowered.interner,
        )
        .is_err()
        {
            continue;
        }
        for program_name in kernel
            .resources
            .iter()
            .filter(|resource| resource.buffer.role == radix_mir::device_program::BufferRole::Input)
        {
            if has_anonymous_param && program_name.version.element_count == 1 {
                continue;
            }
            if !device_inputs.contains_key(&program_name.buffer.name) {
                if produced.contains(&program_name.buffer.name) {
                    continue;
                }
                return Err(vec![
                    mir_issue_diag(
                        diagnostic_path,
                        "package_device_input_missing",
                        format!(
                            "[device] inputs has no value for kernel `{}` input buffer `{}`",
                            kernel.entry, program_name.buffer.name
                        ),
                    )
                    .with_arg("buffer", program_name.buffer.name.clone()),
                ]);
            }
        }
    }
    // Delay synthetic insertion until all checked kernels have passed, so their supplied
    // input map remains the basis for every missing-input decision in this pass.
    for (name, values) in upstream_seeds {
        device_inputs.insert(name, values);
    }
    Ok(device_inputs)
}

/// Preserve the package-MIR seam without device support: always return `Ok(None)`.
/// No device image is built, configuration inspected, or tool invoked in this build.
#[cfg(all(feature = "runner", not(feature = "device-runtime")))]
fn device_section_builder(
    _prepared: &radix::program::mir::PreparedPackageMir<'_>,
    _lowered: &radix::module::mir::LoweredMirUnit<'_>,
    _diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(None)
}

/// Prepare a source package and lend validated MIR to an external-target consumer.
///
/// `input` is a file or package directory accepted by discovery. Reads/analyzes the package,
/// plans its entry with an empty runtime argument vector, links reachable definitions, and
/// validates before calling `run` once. The external-target route keeps the caller's analysis
/// target and can leave library calls provider-backed, unlike interpreted linking.
///
/// The callback borrows the full lowering result with matching arenas and side tables;
/// return owned data in `R`, not references into that scoped result. This adapter does not
/// run the program, build its device section, or write an image. Callback results are returned
/// unchanged inside `Ok`, including a nested `Result` if the caller chooses one.
///
/// # Errors
/// Returns diagnostics for discovery, analysis/qualification, entry/CLI planning, import
/// linking, lowering, validation, or device-manifest projection. No callback runs on failure.
#[cfg(feature = "runner")]
pub fn with_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_lowered_package_mir(config, input, &faber_mir_seams(), run)
}

/// Prepare and lend MIR using interpreted target policy and linked library bodies.
/// Unlike the external-target adapter, resolves the effective executed target through the
/// product seam. Supplies an empty argument vector; preparation diagnostics bypass `run`.
#[cfg(feature = "runner")]
pub(crate) fn with_interpreted_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_interpreted_lowered_package_mir(
        config,
        input,
        &faber_mir_seams(),
        run,
    )
}

/// Prepare interpreted MIR for `check --lower` without binding runtime arguments.
/// The check-specific CLI plan permits inspection of a root entry whose operands will
/// only be available at execution. Returns diagnostics rather than invoking `run` on failure.
#[cfg(feature = "runner")]
pub(crate) fn with_check_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_check_lowered_package_mir(config, input, &faber_mir_seams(), run)
}

/// Link analyzed test roots into validated MIR and lend their remapped function identities.
///
/// Consumes `package`; its roots and local-import graph must correspond to `scope`'s
/// remapping anchor and original `(module path, definition)` identities. No executable
/// package entry is required. Interpreted linking includes library bodies, then remaps
/// functions/types/symbols into one program. The identity map translates original test
/// functions into IDs meaningful only in that returned program.
///
/// Calls `run` once after validation; borrowed program/context/map data cannot escape in
/// `R`. Does not execute tests or open a device, and wraps the callback result unchanged.
///
/// # Errors
/// Returns existing package errors or diagnostics for execution-target qualification,
/// scoping, linking, lowering, validation, or missing remapped test functions.
#[cfg(feature = "runner")]
pub fn with_linked_test_package_mir<R>(
    package: radix::program::analyze::AnalyzedProgram,
    scope: &radix::program::mir::TestPackageScope,
    config: &Config,
    run: impl for<'a> FnOnce(
        &radix::module::mir::ValidatedMir<'a>,
        &radix::program::mir::TestFunctionIds,
    ) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_linked_test_package_mir(
        package,
        scope,
        config,
        &faber_mir_seams(),
        run,
    )
}

/// Construct a package-MIR diagnostic at `path` with a stable machine-readable issue.
/// Adds context only; rendering and exit-status policy belong to the command consumer.
#[cfg(feature = "runner")]
pub(crate) fn mir_issue_diag(
    path: &Path,
    issue: &'static str,
    message: impl Into<String>,
) -> Diagnostic {
    mir_diag(path, message).with_arg("issue", issue)
}

/// Admit a device, prepare a source package, and execute its entry through kernel dispatch.
///
/// `selection` is an already-resolved request; `registry` supplies its available runtimes.
/// This function does not apply manifest/CLI precedence. Admission happens before lowering,
/// and a rejected request never substitutes reference execution. No `[device]` table is
/// required. Host arguments are bound into a revalidated entry; normal host effects and
/// kernel calls then execute in-process. Image construction can still invoke backend tools.
///
/// Returns the discovery receipt printed to stderr. Applies an integer entry return as
/// the host exit status (truncated to `i32`), or the planned CLI exit code if no integer
/// was returned. A host that exits or unwinds may prevent a success value from returning.
/// This convenience wrapper discards run measurements, including partial failure receipts.
///
/// # Errors
/// Returns structured admission, package/argument preparation, image, missing-entry/context,
/// timing-overflow, or runner diagnostics. Kernels omitted from an otherwise usable image
/// remain named refusals when execution reaches them; there is no reference retry.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn run_package_on_device_session<H: radix_mir_runner::Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    host: &mut H,
) -> Result<String, Vec<Diagnostic>> {
    run_package_on_device_session_with_stats(config, input, selection, registry, host, false)
        .map(|run| run.receipt)
}

/// How much of a device run's GPU time the runtime could measure.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceGpuTiming {
    /// At least one launch was timed, and none lacked a measured GPU duration.
    PerLaunch,
    /// Some launches carried a measured GPU duration and some did not.
    Partial,
    /// No launch was timed, including runs with no launches at all.
    Unavailable,
}

#[cfg(all(feature = "runner", feature = "device-runtime"))]
impl DeviceGpuTiming {
    /// Stable stats-artifact spelling: `per-launch`, `partial`, or `unavailable`.
    /// This reports availability, not the measured duration or its precision.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerLaunch => "per-launch",
            Self::Partial => "partial",
            Self::Unavailable => "unavailable",
        }
    }
}

/// One device run's phase receipt: the wall time of each phase the run
/// passes (admission, preparation, image build, module compile, execution),
/// the session runtime counters, the host-side transfer traffic and the host
/// clock spent encoding launches. Captured before exit handling and dispatcher teardown;
/// a failure receipt, when retained, covers only work observed before that failure.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceRunReceipt {
    /// Time spent opening and admitting the device session, in nanoseconds.
    pub admit_ns: u64,
    /// Time spent analysing and lowering the package before the device work,
    /// in nanoseconds.
    pub prepare_ns: u64,
    /// Time spent building the per-kernel device image, in nanoseconds.
    pub image_build_ns: u64,
    /// Time spent compiling the image's modules onto the session, in
    /// nanoseconds.
    pub module_compile_ns: u64,
    /// The session window: host interpretation of the entry plus device
    /// execution, in nanoseconds. Not GPU time; `runtime.gpu_busy_ns` is the
    /// runtime's device-duration counter when measurements are available.
    pub execution_ns: u64,
    /// Snapshot of session runtime counters at the end of the observed execution window.
    pub runtime: radix_device_core::runtime::RuntimeStats,
    /// Host-to-device buffer writes (first uploads and re-uploads).
    pub uploads: u64,
    /// Device-to-host range reads.
    pub downloads: u64,
    /// Bytes host-to-device across every upload.
    pub uploaded_bytes: u64,
    /// Bytes device-to-host across every read.
    pub downloaded_bytes: u64,
    /// Host time spent encoding launches, in nanoseconds, excluding
    /// `host_blocked_ns`.
    pub host_encode_ns: u64,
    /// Host time blocked in commit-and-wait calls inside the launch-encode
    /// window, in nanoseconds; GPU wait, not host work. A subset of
    /// `runtime.blocking_wait_ns`.
    pub host_blocked_ns: u64,
    /// Cumulative host bytes fresh kernel-output twins materialized during
    /// the run: a launch allocates no host array for its output, and the
    /// first host read that needs real bytes materializes the twin once.
    pub host_fresh_output_bytes: u64,
    /// How much of the launch time the runtime could measure.
    pub gpu_timing: DeviceGpuTiming,
    /// The avoidable cross-partition syncs the spanned run's calls implied
    /// (the planner audit's classification; the counters are in
    /// `runtime.span`). Empty on an unspanned device.
    pub span_avoidable: Vec<SpanAvoidable>,
}

/// One planner-audit classification: the entry's syncs of `kind` are
/// avoidable for this reason. A dispatcher fact; the spanning runtime only
/// counts the syncs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanAvoidable {
    /// Kernel entry name as carried by the dispatcher; not a source definition ID.
    pub entry: String,
    /// Stable sync-kind label, such as `own-write-gather` or `first-broadcast`.
    pub kind: &'static str,
    /// Stable planner classification, for example `unbounded-read`, `fusable-with-previous`,
    /// or `layout-conflict`. This is an explanation, not a synchronization counter.
    pub avoidable: &'static str,
    /// Optional class-specific context such as a read set, predecessor, fallback reason,
    /// forcing binding, conflicting entries, or next reader. Current classifiers always
    /// provide `Some`; consumers should tolerate `None` as no additional detail.
    pub detail: Option<String>,
}

/// The result of an in-process device run: the discovery receipt line that was
/// printed, the host-side meter when one was requested, and the run's phase
/// receipt (device time and traffic at each phase boundary).
#[cfg(all(feature = "runner", feature = "device-runtime"))]
#[derive(Debug)]
pub struct DeviceSessionRun {
    /// Discovery receipt rendered at admission and printed by the public session routes.
    pub receipt: String,
    /// Host rows only. Kernel dispatches run on the device, so their time is
    /// reported in `device` rather than as host runner rows. `None` means no host summary
    /// was retained (not requested, or trace-only execution). It is not a zero-cost guarantee:
    /// the dispatcher route meters execution internally even when the summary is discarded.
    pub stats: Option<radix_mir_runner::RunnerStats>,
    /// The inner phase clocks used to report cold-start stages separately.
    pub phases: DeviceRunPhases,
    /// The per-phase device receipt: admission, preparation, image build,
    /// module compile and execution clocks, runtime counters and transfer
    /// traffic.
    pub device: DeviceRunReceipt,
}

/// A failed in-process device run: the diagnostics, and, when the program had
/// started executing, what the run measured up to the failure (the discovery
/// receipt, the host meter when requested, the phase clocks and the device
/// counters). Only failures reported inside a completed runner outcome retain those
/// measurements; failures returned directly during admission, preparation, image build,
/// runner setup, or timing conversion carry diagnostics without a run receipt.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
#[derive(Debug)]
pub struct DeviceSessionFailure {
    /// Structured cause diagnostics, attributed to the package input where available.
    pub diagnostics: Vec<Diagnostic>,
    /// Partial measured run for an error in the runner outcome; `None` when no snapshot
    /// was captured. Absence alone does not prove that execution performed no effects.
    pub run: Option<DeviceSessionRun>,
}

#[cfg(all(feature = "runner", feature = "device-runtime"))]
impl From<Vec<Diagnostic>> for DeviceSessionFailure {
    fn from(diagnostics: Vec<Diagnostic>) -> Self {
        Self {
            diagnostics,
            run: None,
        }
    }
}

/// Run a device session with default shape and optionally return its host runner summary.
///
/// Has the admission, argument binding, execution, receipt, and host-exit behavior of
/// `run_package_on_device_session`. `collect_stats` controls retention of host rows, not
/// device phase/counter collection. False returns `stats == None` on success.
///
/// # Errors
/// Returns the same diagnostics as `run_package_on_device_session`. This wrapper discards
/// partial measurements on failure; use `run_package_on_device_session_shaped` to retain them.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn run_package_on_device_session_with_stats<H: radix_mir_runner::Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    host: &mut H,
    collect_stats: bool,
) -> Result<DeviceSessionRun, Vec<Diagnostic>> {
    run_package_on_device_session_shaped(
        config,
        input,
        selection,
        registry,
        host,
        collect_stats,
        CpuDeviceShape::default(),
    )
    .map_err(|failure| failure.diagnostics)
}

/// Run an explicit session with caller-supplied CPU worker/partition admission settings.
///
/// Admits `selection` against `registry` before spending work on package preparation.
/// `shape` is forwarded to admission; GPU spanning is determined by the registered runtime,
/// not by changing a CPU shape. The admitted class and partition count choose the matching
/// image backend. Preparation timing begins after admission and includes CLI binding.
///
/// Host effects, discovery output, exit handling, and stats retention match
/// `run_package_on_device_session_with_stats`. A successful return contains phase and
/// transfer snapshots even when `collect_stats` is false.
///
/// # Errors
/// Returns admission, preparation, image, or runner diagnostics in `DeviceSessionFailure`.
/// Runtime outcome errors retain a partial run; earlier/direct errors have `run == None`.
/// An elapsed phase that cannot fit `u64` nanoseconds is a diagnostic, not a wrapped counter.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn run_package_on_device_session_shaped<H: radix_mir_runner::Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    host: &mut H,
    collect_stats: bool,
    shape: CpuDeviceShape,
) -> Result<DeviceSessionRun, DeviceSessionFailure> {
    // Admission first: an unavailable explicit device fails before lowering
    // work is spent on it.
    let admitted = admit_device_session(input, selection, registry, shape)?;
    let receipt = admitted.receipt.clone();
    // WHY: taken here, before the preparation call, so the closure can read
    // the analysis/lowering time before any device work starts.
    let route_start = std::time::Instant::now();
    let outcome = radix::program::mir::with_interpreted_bound_package_mir(
        config,
        input,
        host,
        &faber_mir_seams(),
        |lowered, validated, exit_code, host| {
            let prepare_ns = elapsed_nanoseconds(route_start.elapsed())
                .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
            Ok(run_admitted_device_session(
                input,
                admitted,
                lowered,
                validated,
                exit_code,
                host,
                collect_stats,
                prepare_ns,
            ))
        },
    )?;
    outcome
        .map(|(stats, phases)| DeviceSessionRun::new(receipt.clone(), stats, phases))
        .map_err(|failure| failure.into_session_failure(receipt))
}

/// Prepare a package and run on an automatically admitted device only if it declares kernels.
///
/// On normal preparation, inspects and executes the same lowering result. A compute-shader
/// function triggers admission, even if subsequent device emission cannot support it; a
/// kernel-free package returns `Ok(None)` without opening a device or running the entry.
/// The caller must then execute its reference route. Stats, host effects, and exit handling
/// otherwise match `run_package_on_device_session_shaped`.
///
/// If bound preparation fails, a separate host-form `package_declares_kernels` probe decides
/// whether to retry the explicit auto route. A true answer retries preparation after
/// admission; false or a failed probe returns `Ok(None)` for the caller's reference path.
/// An error after the device run is selected is returned, never executed again here.
///
/// # Errors
/// Returns admission, preparation-retry, image, or runner diagnostics. Admission cannot
/// silently select reference execution for a known kernel package. Partial runner-outcome
/// measurements follow `DeviceSessionFailure`; a suppressed preparation/probe error is not
/// itself an `Err` from this adapter.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn run_package_on_device_session_if_kernels<H: radix_mir_runner::Host + ?Sized>(
    config: &Config,
    input: &Path,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    host: &mut H,
    collect_stats: bool,
) -> Result<Option<DeviceSessionRun>, DeviceSessionFailure> {
    // WHY: taken here, before the preparation call, so the closure can read
    // the analysis/lowering time before any device work starts.
    let route_start = std::time::Instant::now();
    let prepared = radix::program::mir::with_interpreted_bound_package_mir(
        config,
        input,
        host,
        &faber_mir_seams(),
        |lowered, validated, exit_code, host| {
            let prepare_ns = elapsed_nanoseconds(route_start.elapsed())
                .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
            if !lowered_declares_kernels(lowered) {
                return Ok(Ok(None));
            }
            Ok(run_declared_kernels_on_device_session(
                input,
                DeviceSelection::Auto,
                registry,
                CpuDeviceShape::default(),
                lowered,
                validated,
                exit_code,
                host,
                collect_stats,
                prepare_ns,
            ))
        },
    );
    match prepared {
        Ok(outcome) => outcome,
        Err(_) if package_declares_kernels(config, input).unwrap_or(false) => {
            run_package_on_device_session_shaped(
                config,
                input,
                DeviceSelection::Auto,
                registry,
                host,
                collect_stats,
                CpuDeviceShape::default(),
            )
            .map(Some)
        }
        Err(_) => Ok(None),
    }
}

/// Admit `selection` over `registry` and run the lowered unit (which declares
/// kernels) on it: the shared body of the `auto` and `cpu` device routes.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
#[allow(clippy::too_many_arguments)]
fn run_declared_kernels_on_device_session<H: radix_mir_runner::Host + ?Sized>(
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    shape: CpuDeviceShape,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    host: &mut H,
    collect_stats: bool,
    prepare_ns: u64,
) -> Result<Option<DeviceSessionRun>, DeviceSessionFailure> {
    let admitted = admit_device_session(input, selection, registry, shape)?;
    let receipt = admitted.receipt.clone();
    run_admitted_device_session(
        input,
        admitted,
        lowered,
        validated,
        exit_code,
        host,
        collect_stats,
        prepare_ns,
    )
    .map(|(stats, phases)| Some(DeviceSessionRun::new(receipt.clone(), stats, phases)))
    .map_err(|failure| failure.into_session_failure(receipt))
}

/// Open session plus the image-backend choice derived from its discovery receipt.
/// The silent opener does not print the receipt; `admit_device_session` adds that effect.
/// Consumed when the image dispatcher takes ownership of the session.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub(crate) struct AdmittedDeviceSession {
    /// Owned admitted session; not interchangeable with another backend's compiled image.
    session: radix_device_core::session::DeviceSession,
    /// Includes spanning posture selected from the admitted partition count.
    backend: super::device::DeviceImageBackend,
    /// Rendered discovery text, retained for success and partial-failure reporting.
    pub(crate) receipt: String,
    /// Time spent opening and admitting the session, in nanoseconds.
    admit_ns: u64,
    /// Capture kernel calls for comparison; traced execution suppresses host exit handling.
    pub(crate) trace_kernels: bool,
}

/// Open the selected device, report the discovery receipt to stderr, and pick the
/// per-kernel image backend. Fails with diagnostics if the registry cannot admit/open
/// the request or admission timing overflows; prints nothing on those failures.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub(crate) fn admit_device_session(
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    cpu: CpuDeviceShape,
) -> Result<AdmittedDeviceSession, Vec<Diagnostic>> {
    let admitted = open_device_session(input, selection, registry, cpu)?;
    eprintln!("{}", admitted.receipt);
    Ok(admitted)
}

/// Open/admit and time a device session without reporting its discovery receipt.
/// Test cases need isolated sessions without interleaving device text into test reports.
/// Requires a device program for admission; an empty admitted result is a diagnostic.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
fn open_device_session(
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    cpu: CpuDeviceShape,
) -> Result<AdmittedDeviceSession, Vec<Diagnostic>> {
    use super::device::DeviceImageBackend;
    use super::host_factory::{discovery_receipt, host_error_diagnostic, open_device_selection};
    use radix_device_core::backend::{DeviceBackend, DeviceClass};
    use radix_device_core::policy::BudgetRequest;
    use radix_device_core::session::DeviceSession;
    use std::time::Instant;

    let admit_start = Instant::now();
    let opened = open_device_selection(registry, selection, true, BudgetRequest::Derived, cpu)
        .map_err(|diagnostic| vec![diagnostic])?
        .ok_or_else(|| {
            vec![mir_diag(
                input,
                "no device was admitted for the device route",
            )]
        })?;
    let receipt = discovery_receipt(&opened);
    let backend = match receipt.class {
        // Spanning runtimes launch lane ranges, so their image must retain that ABI.
        DeviceClass::Backend(DeviceBackend::Metal) if receipt.partitions > 1 => {
            DeviceImageBackend::MetalSpanned
        }
        DeviceClass::Backend(DeviceBackend::Metal) => DeviceImageBackend::Metal,
        // CUDA spanning uses the same lane-range image distinction as Metal spanning.
        DeviceClass::Backend(DeviceBackend::Cuda) if receipt.partitions > 1 => {
            DeviceImageBackend::CudaSpanned
        }
        DeviceClass::Backend(DeviceBackend::Cuda) => DeviceImageBackend::Cuda,
        DeviceClass::Cpu => DeviceImageBackend::Cpu,
    };
    let session =
        DeviceSession::from_opened(opened).map_err(|error| vec![host_error_diagnostic(&error)])?;
    let admit_ns = elapsed_nanoseconds(admit_start.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
    Ok(AdmittedDeviceSession {
        session,
        backend,
        receipt: receipt.render(),
        admit_ns,
        trace_kernels: false,
    })
}

/// The inner phases of one admitted device session, with the dispatcher's own
/// receipt (observed before the dispatcher `Rc` drops at return).
#[cfg(all(feature = "runner", feature = "device-runtime"))]
#[derive(Debug)]
pub struct DeviceRunPhases {
    /// Admission wall time, excluded from preparation.
    admit_ns: u64,
    /// Package preparation and argument-binding wall time after admission or route start.
    prepare_ns: u64,
    /// Host time spent building the per-kernel device image, in nanoseconds.
    pub image_build_ns: u64,
    /// Host time of the image build spent emitting the backend artifact, in
    /// nanoseconds.
    pub image_emission_ns: u64,
    /// Host time of the image build spent compiling the emitted NVVM module to
    /// PTX, in nanoseconds. Zero when that build performs no PTX compilation.
    pub image_ptx_compile_ns: u64,
    /// Host time spent compiling device modules, in nanoseconds.
    pub module_compile_ns: u64,
    /// Wall time spent executing the entry, in nanoseconds.
    pub execution_ns: u64,
    /// Captured while the dispatcher is alive so teardown cannot discard the counters.
    dispatcher: super::device::DispatcherReceipt,
    /// Captured kernel calls; `None` means tracing was not enabled for this run.
    pub kernel_trace: Option<radix_mir_runner::kernel_trace::KernelTrace>,
}

#[cfg(all(feature = "runner", feature = "device-runtime"))]
impl DeviceRunPhases {
    /// Clone a public counter snapshot without consuming these detailed phase clocks.
    /// Timing availability follows timed/untimed launch counts; zero timed launches is
    /// unavailable even if no launch occurred, rather than vacuously fully timed.
    fn into_receipt(&self) -> DeviceRunReceipt {
        let runtime = self.dispatcher.runtime.clone();
        let gpu_timing = if runtime.timed_launch_count == 0 {
            DeviceGpuTiming::Unavailable
        } else if runtime.untimed_launch_count == 0 {
            DeviceGpuTiming::PerLaunch
        } else {
            DeviceGpuTiming::Partial
        };
        DeviceRunReceipt {
            admit_ns: self.admit_ns,
            prepare_ns: self.prepare_ns,
            image_build_ns: self.image_build_ns,
            module_compile_ns: self.module_compile_ns,
            execution_ns: self.execution_ns,
            runtime,
            uploads: self.dispatcher.transfers.uploads,
            downloads: self.dispatcher.transfers.downloads,
            uploaded_bytes: self.dispatcher.transfers.uploaded_bytes,
            downloaded_bytes: self.dispatcher.transfers.downloaded_bytes,
            host_encode_ns: self.dispatcher.host_encode_ns,
            host_blocked_ns: self.dispatcher.host_blocked_ns,
            host_fresh_output_bytes: self.dispatcher.host_fresh_output_bytes,
            gpu_timing,
            span_avoidable: self
                .dispatcher
                .span_avoidable
                .iter()
                .map(|(entry, class)| SpanAvoidable {
                    entry: entry.clone(),
                    kind: class.kind().as_str(),
                    avoidable: class.name(),
                    detail: class.detail(),
                })
                .collect(),
        }
    }
}

/// A session kernel dispatcher built over one lowered unit, with the time its
/// image build and module compile took.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
struct SessionDispatcher {
    dispatcher: std::rc::Rc<std::cell::RefCell<super::device::SessionKernelDispatcher>>,
    image_build_ns: u64,
    image_timing: super::device::DeviceImageTiming,
    module_compile_ns: u64,
}

/// Build the device image from the lowered unit and the kernel dispatcher
/// that launches it through the admitted session. A unit with no kernel that
/// lowers to the device fails closed (`E_DEVICE_NONE_ADMITTED`). `lowered` supplies image
/// metadata; `validated` may be its argument-bound clone, but must preserve function, type,
/// symbol, and resource identities. Requires an interner in the validation context.
///
/// Image generation may invoke backend tools; CPU images are installed in the shared lane
/// engine before compilation. The result owns the session through its dispatcher. Omitted
/// or refused functions are registered as named call-time errors, not reference fallbacks.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
fn session_dispatcher(
    input: &Path,
    admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
) -> Result<SessionDispatcher, Vec<Diagnostic>> {
    use super::device::{SessionKernelDispatcher, device_image_for_lowered_with};
    use super::host_factory::host_error_diagnostic;
    use std::time::Instant;

    /// Resolve each distinct struct element layout used by kernel resources.
    /// Unresolvable layouts are omitted, leaving later dispatch to refuse unsupported
    /// record types instead of inventing a byte layout. IDs belong to `validation`.
    fn record_layouts(
        units: &[radix_mir::KernelUnit],
        validation: &radix_mir::MirValidationContext<'_>,
    ) -> std::collections::HashMap<
        radix_types::TypeId,
        std::sync::Arc<radix_mir_runner::dense::RecordLayout>,
    > {
        let types = validation.types.as_table();
        let mut records = std::collections::HashMap::new();
        for resource in units.iter().flat_map(|unit| &unit.resources) {
            let ty = resource.version.element_ty.semantic_id();
            if matches!(types.get(ty), radix_types::Type::Struct(_))
                && !records.contains_key(&ty)
                && let Ok(layout) = radix_mir_runner::dense::RecordLayout::resolve(ty, validation)
            {
                records.insert(ty, std::sync::Arc::new(layout));
            }
        }
        records
    }

    let AdmittedDeviceSession {
        session, backend, ..
    } = admitted;
    let image_start = Instant::now();
    let cuda = matches!(
        backend,
        super::device::DeviceImageBackend::Cuda | super::device::DeviceImageBackend::CudaSpanned
    );
    let cuda_libdevice = if cuda {
        super::resolve_cuda_libdevice(input).map_err(|diagnostic| vec![*diagnostic])?
    } else {
        None
    };
    let (mut image, omitted, image_timing) =
        device_image_for_lowered_with(lowered, backend, cuda_libdevice.as_deref(), true).map_err(
            |mut diagnostics| {
                super::device::attach_dependency_cycle_locations(&mut diagnostics, input);
                diagnostics
            },
        )?;
    let image_build_ns = elapsed_nanoseconds(image_start.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
    if image.kernels.is_empty() {
        let reasons = omitted
            .iter()
            .map(|(_, reason)| reason.clone())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(vec![
            mir_issue_diag(
                input,
                "E_DEVICE_NONE_ADMITTED",
                format!("no kernel of this package lowers to the device: {reasons}"),
            )
            .with_arg("code", "E_DEVICE_NONE_ADMITTED".to_owned()),
        ]);
    }
    // Owned slabs are CUDA spanning only. The plan lays out only the roles the
    // spanning runtime can launch, so it must read the image before the
    // dispatcher takes its parts.
    let placement = matches!(backend, super::device::DeviceImageBackend::CudaSpanned).then(|| {
        super::device::placement_plan(lowered, &image, super::device::SlabRole::launchable)
    });
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .ok_or_else(|| vec![mir_diag(input, "device run requires interner context")])?;
    let omissions: Vec<(radix_mir::MirFunctionId, String)> = omitted
        .iter()
        .map(|(id, reason)| {
            let name = validated
                .program()
                .functions
                .iter()
                .find(|function| function.id == *id)
                .and_then(|function| function.name)
                .map_or_else(|| id.0.to_string(), |s| interner.resolve(s).to_owned());
            (
                *id,
                format!("kernel `{name}` has no device kernel: {reason}"),
            )
        })
        .collect();
    // The CPU lane image must resolve before the session compiles its token.
    if let Some(cpu) = &image.cpu {
        super::device::CpuLaneEngine::shared().install(cpu);
    }
    let extents = image.extents;
    let empty_reductions = image.empty_reductions;
    let genus_layouts = image.genus_layouts;
    let fault_sites = image.fault_sites;
    let backward = std::mem::take(&mut image.backward);
    let param_buffers = std::mem::take(&mut image.param_buffers);
    let result_buffers = std::mem::take(&mut image.result_buffers);
    let refusals: Vec<(radix_mir::MirFunctionId, String)> = std::mem::take(&mut image.refused)
        .into_iter()
        .map(|(id, reason)| {
            let name = validated
                .program()
                .functions
                .iter()
                .find(|function| function.id == id)
                .and_then(|function| function.name)
                .map_or_else(|| id.0.to_string(), |s| interner.resolve(s).to_owned());
            (
                id,
                format!("kernel `{name}` cannot run as a unit sequence: {reason}"),
            )
        })
        .collect();
    let lane_ranges = std::mem::take(&mut image.lane_ranges);
    let slab_origins = std::mem::take(&mut image.slab_origins);
    let write_maps = std::mem::take(&mut image.write_maps);
    let fusions = std::mem::take(&mut image.fusions);
    let units: Vec<radix_mir::KernelUnit> =
        image.kernels.into_iter().map(|(_, unit)| unit).collect();
    let dispatcher_start = Instant::now();
    let fused_entries = fusions.iter().map(|fused| fused.entry.clone()).collect();
    // Record tensors need typed row layouts, not scalar-byte guesses. Resolve them
    // against the same type/validation tables that the dispatcher will use.
    let records = record_layouts(&units, validated.validation());
    let dispatcher = SessionKernelDispatcher::with_fused_entries_and_records(
        session,
        image.artifact,
        units,
        fused_entries,
        validated.validation().types.as_table(),
        records,
    )
    .map_err(|error| vec![host_error_diagnostic(&error)])?;
    let module_compile_ns = elapsed_nanoseconds(dispatcher_start.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
    dispatcher.borrow_mut().set_omissions(omissions);
    dispatcher.borrow_mut().set_refusals(refusals);
    dispatcher.borrow_mut().set_result_buffers(
        result_buffers
            .into_iter()
            .map(|(function, row)| (function, row.into_iter().map(|id| id.0).collect()))
            .collect(),
    );
    dispatcher.borrow_mut().set_param_buffers(
        param_buffers
            .into_iter()
            .map(|(function, row)| {
                (
                    function,
                    row.into_iter()
                        .map(|buffer| buffer.map(|id| id.0))
                        .collect(),
                )
            })
            .collect(),
    );
    dispatcher.borrow_mut().set_scalars_by_buffer(cuda);
    dispatcher.borrow_mut().set_extents(extents);
    dispatcher
        .borrow_mut()
        .set_empty_reductions(empty_reductions);
    dispatcher.borrow_mut().set_write_maps(write_maps);
    dispatcher.borrow_mut().set_reduce_fusions(fusions);
    if matches!(
        backend,
        super::device::DeviceImageBackend::MetalSpanned
            | super::device::DeviceImageBackend::CudaSpanned
    ) {
        dispatcher.borrow_mut().set_span(lane_ranges, slab_origins);
    }
    if let Some(plan) = placement {
        dispatcher.borrow_mut().set_placement(plan);
    }
    dispatcher.borrow_mut().set_backward_functions(backward);
    dispatcher.borrow_mut().set_inferred_entries(
        lowered
            .device_function_metadata
            .iter()
            .filter_map(|(variant, row)| {
                (row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry)
                    .then_some((row.identity.parent, *variant))
            }),
    );
    super::device::install_fault_sites(&fault_sites, |entry, sites| {
        dispatcher.borrow_mut().set_fault_sites(entry, sites);
    });
    dispatcher
        .borrow_mut()
        .set_genus_layouts(genus_layouts, interner.clone());
    Ok(SessionDispatcher {
        dispatcher,
        image_build_ns,
        image_timing,
        module_compile_ns,
    })
}

/// Build the device image from the lowered unit and run the argument-bound
/// entry on the MIR runner under kernel dispatch through the admitted session.
///
/// `validated` must be an identity-preserving bound form of `lowered`; `prepare_ns` is the
/// caller's already-measured preparation duration. On success snapshots counters before
/// host exit handling. Integer entry returns override `exit_code`; `None` means no planned
/// fallback exit. Traced runs return the trace with no stats summary and do not apply exit.
///
/// # Errors
/// Returns setup/runner/timing diagnostics. Only errors inside a returned runner outcome
/// retain stats/phases; direct runner errors return no partial snapshot. Host callbacks can
/// terminate or unwind, so returning a receipt is conditional on those callbacks returning.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub(crate) fn run_admitted_device_session<H: radix_mir_runner::Host + ?Sized>(
    input: &Path,
    admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    host: &mut H,
    collect_stats: bool,
    prepare_ns: u64,
) -> Result<(Option<radix_mir_runner::RunnerStats>, DeviceRunPhases), DeviceRunFailure> {
    use std::time::Instant;

    let admit_ns = admitted.admit_ns;
    let trace_kernels = admitted.trace_kernels;
    let SessionDispatcher {
        dispatcher,
        image_build_ns,
        image_timing,
        module_compile_ns,
    } = session_dispatcher(input, admitted, lowered, validated)?;
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .ok_or_else(|| vec![mir_diag(input, "device run requires interner context")])?;
    let names = radix_mir::names::MirNames::new(
        validated.program(),
        validated.validation().types.as_table(),
        interner,
    );
    let entry = names
        .explicit_entry_function()
        .map(|function| function.id)
        .ok_or_else(|| vec![mir_diag(input, radix_mir::names::NO_ENTRY_FUNCTION)])?;
    let hook: radix_mir_runner::kernel_dispatch::ResidencyHook = dispatcher.clone();
    let runner_diagnostics = |errors: Vec<radix_mir_runner::RunnerError>| {
        errors
            .into_iter()
            .map(|error| {
                let exit_status = error.exit_status().to_string();
                // A device error keeps its stable `E_DEVICE_*` code as the
                // diagnostic issue, so the terminal prints `error: <code>: ..`.
                let issue = if error.issue.starts_with("E_DEVICE_") {
                    error.issue.clone()
                } else {
                    "device_run_failed".to_owned()
                };
                mir_diag(input, error.message)
                    .with_arg("issue", issue)
                    .with_arg("code", error.issue)
                    .with_arg("exit_status", exit_status)
            })
            .collect::<Vec<_>>()
    };
    // The dispatcher outcome carries the entry's evaluated return: the MIR
    // entry pass lowers an `exit <expr>` tail as an int-returning entry, so a
    // `numerus` return is the process status and the planned constant is only
    // the fallback for a vacuum entry (the same rule as the FMIR image and the
    // plain runner route). Reading the return on the unmetered arm too keeps a
    // dynamic exit from being silently dropped now that plan time admits it.
    let execution_start = Instant::now();
    let outcome = if trace_kernels {
        radix_mir_runner::run_function_with_kernel_trace(
            validated,
            entry,
            host,
            radix_mir_runner::RunnerKernelPolicy::Dispatch,
            Some(&hook),
            &lowered
                .device_function_metadata
                .values()
                .filter(|row| row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry)
                .map(|row| row.identity.parent)
                .collect::<Vec<_>>(),
        )
    } else {
        radix_mir_runner::run_function_with_kernel_dispatcher_and_stats(
            validated, entry, host, &hook,
        )
    }
    .map_err(runner_diagnostics)?;
    let execution_ns = elapsed_nanoseconds(execution_start.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
    // WHY: taken here, before the exit handling (`host.exit` panics in tests)
    // and while the dispatcher `Rc` is still alive; the receipt is dropped with
    // the dispatcher at return otherwise. A failed run keeps it too: the
    // counters up to the fault are the failure's receipt.
    let dispatcher_receipt = dispatcher.borrow().receipt();
    let phases = DeviceRunPhases {
        admit_ns,
        prepare_ns,
        image_build_ns,
        image_emission_ns: image_timing.emission_ns,
        image_ptx_compile_ns: image_timing.ptx_compile_ns,
        module_compile_ns,
        execution_ns,
        dispatcher: dispatcher_receipt,
        kernel_trace: outcome.kernel_trace.clone(),
    };
    if let Err(errors) = outcome.result {
        return Err(DeviceRunFailure {
            diagnostics: runner_diagnostics(errors),
            partial: Some((collect_stats.then_some(outcome.stats), phases)),
        });
    }
    // A traced run is a measurement: the entry's exit status is not applied.
    if trace_kernels {
        return Ok((None, phases));
    }
    if let Some(radix_mir_runner::Value::Int(code)) = outcome.return_value {
        // WHY: a process exit status is `i32` while the Faber `numerus`
        // carrier is `i64`; truncate exactly as the trap path does.
        #[allow(clippy::cast_possible_truncation)]
        let exit_code = code as i32;
        host.exit(exit_code);
    } else if let Some(code) = exit_code {
        host.exit(code);
    }
    Ok((collect_stats.then_some(outcome.stats), phases))
}

/// A failed `run_admitted_device_session`: the diagnostics, and the host
/// meter and phase clocks of a run that failed after it started executing.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub(crate) struct DeviceRunFailure {
    /// Cause diagnostics, including stable device issue and runner exit-status arguments.
    pub(crate) diagnostics: Vec<Diagnostic>,
    /// Captured outcome-error measurements; absent for failures before snapshot creation.
    partial: Option<(Option<radix_mir_runner::RunnerStats>, DeviceRunPhases)>,
}

#[cfg(all(feature = "runner", feature = "device-runtime"))]
impl From<Vec<Diagnostic>> for DeviceRunFailure {
    fn from(diagnostics: Vec<Diagnostic>) -> Self {
        Self {
            diagnostics,
            partial: None,
        }
    }
}

#[cfg(all(feature = "runner", feature = "device-runtime"))]
impl DeviceRunFailure {
    /// Pair any captured phases with their admission text without inventing an empty run.
    fn into_session_failure(self, receipt: String) -> DeviceSessionFailure {
        DeviceSessionFailure {
            diagnostics: self.diagnostics,
            run: self
                .partial
                .map(|(stats, phases)| DeviceSessionRun::new(receipt, stats, phases)),
        }
    }
}

#[cfg(all(feature = "runner", feature = "device-runtime"))]
impl DeviceSessionRun {
    /// Derive the public receipt from the same phase snapshot retained for detailed output.
    fn new(
        receipt: String,
        stats: Option<radix_mir_runner::RunnerStats>,
        phases: DeviceRunPhases,
    ) -> Self {
        Self {
            receipt,
            stats,
            device: phases.into_receipt(),
            phases,
        }
    }
}

/// Probe source-package MIR for at least one compute-shader function without execution.
///
/// Clones `config` with host-kernel lowering and uses interpreted linking, preserving shader
/// stage metadata while avoiding device-form refusals. This separates kernel declaration
/// from device emission support: true does not prove any kernel can run on the requested
/// device. A kernel-free or empty lowered program is false.
///
/// Reads and prepares the package, with an empty runtime argument vector, but opens no
/// session, prints no discovery receipt, and does not execute the entry. Host-form lowering
/// can itself fail; successful front-end analysis is not a guarantee that this probe succeeds.
///
/// # Errors
/// Returns discovery, analysis, CLI/entry planning, linking, lowering/validation, or
/// device-manifest diagnostics from the interpreted preparation path.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn package_declares_kernels(config: &Config, input: &Path) -> Result<bool, Vec<Diagnostic>> {
    let host_form = config.clone().with_host_kernels();
    with_interpreted_lowered_package_mir(&host_form, input, lowered_declares_kernels)
}

/// Whether a lowered unit contains a compute-shader function. The lowered
/// `shader_stage` is the one authority for "declares a kernel"; no attribute
/// scan answers it.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
fn lowered_declares_kernels(lowered: &radix::module::mir::LoweredMirUnit<'_>) -> bool {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .any(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
}

/// The registry of the `--device cpu` route: one CPU runtime over the
/// process-wide lane engine. Registers a runtime without opening a session or executing
/// kernels. `workers == None` chooses half the available cores, at least one; the total
/// budget is shared across logical partitions, not multiplied by their count.
///
/// The normal `auto` route uses the system registry instead. Callers constructing this
/// registry explicitly are responsible for choosing a matching CPU admission request.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn cpu_device_registry(
    workers: Option<std::num::NonZeroU32>,
) -> radix_device_core::registry::DeviceRegistry {
    let workers = workers
        .or_else(default_cpu_workers)
        .map_or(std::num::NonZeroUsize::MIN, |workers| {
            std::num::NonZeroUsize::try_from(workers).unwrap_or(std::num::NonZeroUsize::MAX)
        });
    let mut registry = radix_device_core::registry::DeviceRegistry::new();
    registry.register(Box::new(radix_device_cpu::CpuRuntime::new(
        super::device::CpuLaneEngine::shared(),
        workers,
    )));
    registry
}

/// Run a kernel-declaring package through a CPU session and shared worker budget.
///
/// Resolves missing `cpu.workers` to half the available cores, at least one, and constructs
/// a CPU-only registry. `cpu.partitions` shares those workers across logical partitions;
/// it does not promise affinity or separate core sets. Prepares and binds arguments before
/// deciding whether to admit. `collect_stats`, host effects, receipts, and exit handling
/// otherwise follow `run_package_on_device_session_shaped`.
///
/// Returns `Ok(None)` without execution for a kernel-free result. If preparation fails,
/// probes the host form: a known kernel package returns the original diagnostics; false
/// or a failed probe returns `Ok(None)` so the caller can report/run its reference route.
/// A device execution error is never retried as reference execution here.
///
/// # Errors
/// Returns preparation errors for a package known to declare kernels, or CPU admission,
/// image, and runner errors. Runtime outcome failures can retain partial measurements in
/// `DeviceSessionFailure`; setup/direct failures do not.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn run_package_on_cpu_device_session<H: radix_mir_runner::Host + ?Sized>(
    config: &Config,
    input: &Path,
    cpu: CpuDeviceShape,
    host: &mut H,
    collect_stats: bool,
) -> Result<Option<DeviceSessionRun>, DeviceSessionFailure> {
    let cpu = CpuDeviceShape {
        workers: cpu.workers.or_else(default_cpu_workers),
        ..cpu
    };
    let mut registry = cpu_device_registry(cpu.workers);
    // WHY: taken here, before the preparation call, so the closure can read
    // the analysis/lowering time before any device work starts.
    let route_start = std::time::Instant::now();
    let prepared = radix::program::mir::with_interpreted_bound_package_mir(
        config,
        input,
        host,
        &faber_mir_seams(),
        |lowered, validated, exit_code, host| {
            let prepare_ns = elapsed_nanoseconds(route_start.elapsed())
                .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
            if !lowered_declares_kernels(lowered) {
                return Ok(Ok(None));
            }
            Ok(run_declared_kernels_on_device_session(
                input,
                DeviceSelection::Cpu,
                &mut registry,
                cpu,
                lowered,
                validated,
                exit_code,
                host,
                collect_stats,
                prepare_ns,
            ))
        },
    );
    match prepared {
        Ok(outcome) => outcome,
        // A failed preparation of a package without kernels is reported by
        // the reference route, as for `auto`.
        Err(diagnostics) if package_declares_kernels(config, input).unwrap_or(false) => {
            Err(diagnostics.into())
        }
        Err(_) => Ok(None),
    }
}

/// The shape of the `--device cpu` logical device: the total worker count
/// (`--threads N`) and virtual partitions sharing that budget (`--partitions N`).
/// `Default` leaves worker resolution to the route and requests one partition. This is
/// CPU admission configuration, not a command to construct a spanning GPU registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuDeviceShape {
    /// Total CPU workers across every partition; `None` selects the route default,
    /// normally half the available cores, at least one.
    pub workers: Option<std::num::NonZeroU32>,
    /// Nonzero virtual partition count for one logical CPU device; defaults to one.
    /// Does not multiply `workers` or establish independent memory ownership.
    pub partitions: std::num::NonZeroU32,
}

impl Default for CpuDeviceShape {
    fn default() -> Self {
        Self {
            workers: None,
            partitions: std::num::NonZeroU32::MIN,
        }
    }
}

/// The CPU device's default worker count: half the available cores, at
/// least one. Failed core discovery is treated as one core; very large counts saturate
/// to `u32::MAX`. The `max(1)` construction makes the returned option always `Some`.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
fn default_cpu_workers() -> Option<std::num::NonZeroU32> {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    std::num::NonZeroU32::new(u32::try_from(cores / 2).unwrap_or(u32::MAX).max(1))
}

/// Construct the ordinary system GPU registry: unspanned Metal and one CUDA partition.
///
/// Registers CUDA only when the driver-library probe succeeds. On macOS, registers Metal
/// only if the first enumerated device opens. Empty registries and ignored Metal open
/// failures are allowed here; selection/admission returns the eventual diagnostics.
/// This probes system resources but executes no package, opens no run session, prints no
/// receipt, and adds no CPU runtime. Registration alone does not prove device availability.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn system_device_registry() -> radix_device_core::registry::DeviceRegistry {
    system_device_registry_spanning(MetalSpan::Unspanned, 1)
}

/// Metal runtime-registration posture for one physical device.
/// Controls allocation/queue sharing; admission chooses the eventual logical partitions.
/// On non-macOS hosts this value has no Metal registration effect.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalSpan {
    /// One ordinary Metal runtime without a spanning wrapper.
    Unspanned,
    /// One allocation owner and queue shared by all logical partitions.
    Shared,
    /// Separate stores and queues for transport tests on one physical GPU.
    PrivateCopies,
}

/// Construct a GPU registry with explicit Metal memory-sharing and CUDA partition policy.
///
/// Forwards `cuda_partitions` to the CUDA runtime factory when its library probe succeeds;
/// a multi-device request is admitted later, not guaranteed here. On macOS, tries only the
/// first enumerated Metal device. `Shared` wraps one opened runtime; `PrivateCopies` uses
/// a factory that reopens the same physical device for independent stores and queues.
/// Failed initial Metal opens or private-wrapper construction omit Metal without a
/// diagnostic. These setup probes can access drivers, but do not run package code.
///
/// Returns a possibly empty registry with no CPU runtime. The caller must perform
/// selection/admission and handle its errors; this function does not validate the package
/// or print discovery output. Partition availability and budgets are admission obligations.
#[cfg(all(feature = "runner", feature = "device-runtime"))]
pub fn system_device_registry_spanning(
    metal_span: MetalSpan,
    cuda_partitions: u32,
) -> radix_device_core::registry::DeviceRegistry {
    let mut registry = radix_device_core::registry::DeviceRegistry::new();
    if radix_device_cuda::driver_library_present() {
        registry.register(radix_device_cuda::system_runtime_for_partitions(
            cuda_partitions,
        ));
    }
    #[cfg(target_os = "macos")]
    if let Some(info) = radix_device_metal::system_devices().into_iter().next()
        && let Ok(driver) = radix_device_metal::SystemMetalDriver::open(info.registry_id)
    {
        if metal_span == MetalSpan::PrivateCopies {
            let registry_id = info.registry_id;
            let mut first = Some(driver);
            let factory: radix_device_core::span::ChildFactory = Box::new(move || {
                let driver = match first.take() {
                    Some(driver) => driver,
                    None => radix_device_metal::SystemMetalDriver::open(registry_id).map_err(
                        |error| {
                            radix_device_core::HostError::invalid_args(format!(
                                "a Metal partition driver did not open: {error:?}"
                            ))
                        },
                    )?,
                };
                Ok(Box::new(radix_device_metal::MetalRuntime::new(driver))
                    as Box<dyn radix_device_core::runtime::DeviceRuntime>)
            });
            if let Ok(spanning) = radix_device_core::span::SpanningRuntime::new(factory) {
                registry.register(Box::new(spanning));
            }
        } else if metal_span == MetalSpan::Shared {
            registry.register(Box::new(radix_device_core::span::SpanningRuntime::shared(
                Box::new(radix_device_metal::MetalRuntime::new(driver)),
            )));
        } else {
            registry.register(Box::new(radix_device_metal::MetalRuntime::new(driver)));
        }
    }
    registry
}
