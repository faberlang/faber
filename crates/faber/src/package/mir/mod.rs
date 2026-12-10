//! Product policy, device payload assembly, and in-process execution for package MIR.
//!
//! `radix::program::mir` owns package analysis, linking, arena/identity merging, lowering,
//! validation, and portable FMIR image construction. This module supplies those operations with
//! product callbacks and exposes scoped probes. It also owns device-session admission and the
//! handoff from an argument-bound host entry to per-kernel device dispatch. The `manifest` sibling
//! projects product settings; `cpu_proba` adapts session setup for package tests.
//!
//! Source probes take an absolute package directory, manifest, or source path plus `Config`.
//! Test linking instead consumes an already-analyzed graph with coherent per-node HIR and side
//! tables. Callbacks receive validated MIR and its matching lowering metadata; their borrows may
//! not escape. Device execution keeps the original lowered unit for image metadata and uses a
//! separately validated, argument-bound clone for host execution. Function/type/symbol identities
//! must remain consistent between these carriers; bare MIR is not a substitute for either one.
//!
//! Explicit sessions admit before preparation; automatic and CPU routes prepare first so a
//! kernel-free package can be declined without opening a device. Admitted routes do not retry a
//! failed execution on the reference runner. Failures return diagnostics, with partial measurements
//! for recorded runtime failures. Host effects are not rolled back, and host panics/exits escape.
//! Setup can read sources, manifests, libraries, and toolchain data, print a discovery line to
//! stderr, install a shared CPU image, compile device modules, and execute package code. Device
//! backend construction may invoke toolchain helpers; these APIs do not promise sandboxing.
//! Product commands own final reporting; compiler `routes` and `image` own non-session FMIR routes.
#![allow(dead_code)] // Binary and library targets exercise different package runner surfaces.

#[cfg(all(feature = "run", feature = "device-runtime"))]
/// Fresh CPU dispatch sessions and linked-MIR callbacks for package test consumers.
pub mod cpu_proba;
#[cfg(any(feature = "run", feature = "mir-clif"))]
mod manifest;
#[cfg(all(feature = "run", feature = "device-runtime"))]
mod registry_source;
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub use registry_source::{LazySystemRegistry, RegistrySource};

#[cfg(all(feature = "interpreter", test))]
#[path = "mir_test.rs"]
mod tests;

#[cfg(all(test, feature = "run", feature = "device-runtime"))]
#[path = "device_admission_test.rs"]
mod device_admission_tests;

#[cfg(all(
    feature = "interpreter",
    all(test, feature = "run", feature = "device-runtime", target_os = "macos")
))]
#[path = "auto_device_test.rs"]
mod auto_device_tests;

#[cfg(any(feature = "run", feature = "mir-clif"))]
use radix::module::diagnostics::Diagnostic;
#[cfg(any(feature = "run", feature = "mir-clif"))]
use radix::module::driver::Config;
#[cfg(any(feature = "run", feature = "mir-clif"))]
use std::path::Path;

#[cfg(feature = "device-runtime")]
use radix::program::mir::DeviceSelection;
#[cfg(feature = "run")]
use radix::program::mir::mir_diag;

#[cfg(all(feature = "run", feature = "device-runtime"))]
/// Convert a wall-clock interval to receipt units; `None` refuses overflow rather than wrapping.
fn elapsed_nanoseconds(duration: std::time::Duration) -> Option<u64> {
    u64::try_from(duration.as_nanos()).ok()
}

/// Construct the product callbacks consumed by `radix::program::mir`.
///
/// Supplies analysis policy, execution-target resolution, library-cache configuration, manifest
/// device projection, device payload construction, and this binary's package version. Constructing
/// the bundle performs no I/O; invoking its callbacks can read files, return diagnostics, or build
/// device artifacts. The version identifies the toolchain, not an artifact validation result.
#[cfg(any(feature = "run", feature = "mir-clif"))]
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

/// Build an optional FMIR device payload from one coherent prepared/lowered package.
///
/// `Ok(None)` means the manifest projection did not opt in, or no device program was extracted.
/// Otherwise validate the step policy, require Metal-compatible participating kernels, resolve
/// external input values, assemble the section with no backend artifacts, and publish its KIR
/// class records. `diagnostic_path` labels errors; dependency-cycle locations use the prepared
/// entry path. This builds a payload, not a session.
///
/// # Errors
/// Returns extraction, Metal requirement, missing input, KIR record,
/// or section-build diagnostics. No partial section is returned.
#[cfg(all(feature = "run", feature = "device-runtime"))]
fn device_section_builder(
    prepared: &radix::program::mir::PreparedPackageMir<'_>,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    // Payload construction is opt-in through the manifest projection, independently of
    // in-process runs, which can dispatch kernels without a declared device surface.
    if !prepared.device_declared {
        return Ok(None);
    }
    let Some((program, semantics, _step_ids, emissions)) =
        super::device::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions {
                // A product or row operation launches bare (the KIR recipes): the computation
                // fused around it is its own kernel, matching the run route's image.
                split_recipes: true,
                ..radix_kir_lower::device_program::DeviceProgramBuildOptions::default()
            },
            None,
        )
        .map_err(|mut diagnostics| {
            super::device::attach_dependency_cycle_locations(
                &mut diagnostics,
                &prepared.entry_path,
            );
            diagnostics
        })?
    else {
        // Absence of an extracted program supplies no payload; execution-route admission
        // remains a separate decision and must not be inferred from this optional result.
        return Ok(None);
    };
    // A kernel Metal's requirement row refuses stops the build by name before
    // any records are published. The refusal names the refused width and its
    // entry-source line.
    let refused = super::device::metal_refused_kernels(lowered);
    if let Some((id, reason)) = refused
        .iter()
        .find(|(id, _)| program.kernels.iter().any(|kernel| kernel.function == *id))
    {
        let located = lowered
            .device_function_metadata
            .get(id)
            .and_then(|row| row.width_refusal)
            .and_then(|refusal| super::device::width_refusal_location(diagnostic_path, refusal))
            .map_or_else(|| reason.clone(), |at| format!("{reason} ({at})"));
        let kernel_name = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == *id)
            .and_then(|function| function.name)
            .map_or_else(
                || id.0.to_string(),
                |s| lowered.interner.resolve(s).to_owned(),
            );
        return Err(vec![
            mir_issue_diag(
                diagnostic_path,
                super::device::TARGET_REQUIREMENTS_ISSUE,
                located.clone(),
            )
            .with_arg("target", "Metal")
            .with_arg("kernel", kernel_name)
            .with_arg("detail", located),
        ]);
    }
    // The current wire spells buffer elements as f32. Do not let a newly
    // representable permutation silently package a different scalar carrier.
    let types = lowered.validated.validation().types.as_table();
    if program.kernels.iter().any(|kernel| {
        matches!(
            kernel.plan,
            radix_kir_lower::kernel_plan::CollectionKernelPlan::Permute(_)
        ) && kernel.resources.iter().any(|resource| {
            !radix_mir_fmir::schema::permute_wire_f32_carrier(types, resource.version.element_ty)
        })
    }) {
        return Err(vec![mir_issue_diag(
            diagnostic_path,
            "permute_wire_element_type_not_yet",
            "permutation wire projection currently supports only f32 carriers",
        )]);
    }
    let device_inputs = resolve_device_inputs(prepared, lowered, &program, diagnostic_path)?;
    let selection = prepared.device_selection.unwrap_or(DeviceSelection::Auto);
    // Each kernel's emitted body, by entry: KIR lowering reads them.
    #[cfg(all(
        feature = "device",
        any(
            feature = "mir-metal",
            feature = "kir-amdgcn",
            feature = "kir-amdgcn-direct",
            feature = "kir-ptx"
        )
    ))]
    let emissions: std::collections::BTreeMap<String, radix_kir_lower::KernelEmission> = program
        .kernels
        .iter()
        .map(|kernel| kernel.entry.clone())
        .zip(emissions)
        .collect();
    #[cfg(not(all(
        feature = "device",
        any(
            feature = "mir-metal",
            feature = "kir-amdgcn",
            feature = "kir-amdgcn-direct",
            feature = "kir-ptx"
        )
    )))]
    drop(emissions);
    #[allow(
        unused_mut,
        reason = "only a build with KIR printers fills the KIR records"
    )]
    let mut section = super::device::device_section_for_program(
        &program,
        &semantics,
        &super::device::DeviceSectionBuild {
            selection,
            inputs: &device_inputs,
        },
    )?;
    // The class records of the kernels whose launch KIR owns, for every
    // target a printer is built for (launch ownership).
    #[cfg(all(
        feature = "device",
        any(
            feature = "mir-metal",
            feature = "kir-amdgcn",
            feature = "kir-amdgcn-direct",
            feature = "kir-ptx"
        )
    ))]
    {
        section.device_program.kir = super::device::row_wire_records(
            &program.kernels,
            &emissions,
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
        )
        .map_err(|message| {
            vec![mir_issue_diag(
                diagnostic_path,
                "device_kir_records",
                message,
            )]
        })?;
        section.device_program.kir.extend(
            super::device::attention_wire_records(
                &program.kernels,
                &emissions,
                lowered.validated.validation().types.as_table(),
                &lowered.device_function_metadata,
            )
            .map_err(|message| {
                vec![mir_issue_diag(
                    diagnostic_path,
                    "device_kir_records",
                    message,
                )]
            })?,
        );
        section
            .device_program
            .kir
            .sort_by(|a, b| a.entry.cmp(&b.entry));
    }
    Ok(Some(section))
}

/// Clone declared input values and supply eligible synthetic reverse-AD seeds.
///
/// Names refer to extracted program buffers. Any output name in the program is considered
/// internally produced, so it needs no external value. For a function with any anonymous
/// parameter, an otherwise unbound, unproduced one-element input is seeded with `1.0`; the test
/// is function-wide, not a direct parameter-to-resource match. Explicit values are retained.
/// Missing functions and functions without an admitted storage-buffer signature skip the
/// missing-input check. This checks binding presence only, not vector lengths or element ranges.
///
/// # Errors
/// Returns `package_device_input_missing` for an unbound external input on a checked signature.
#[cfg(all(feature = "run", feature = "device-runtime"))]
fn resolve_device_inputs(
    prepared: &radix::program::mir::PreparedPackageMir<'_>,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    program: &radix_kir_lower::device_program::DeviceProgram,
    diagnostic_path: &Path,
) -> Result<std::collections::BTreeMap<String, Vec<f32>>, Vec<Diagnostic>> {
    let mut device_inputs = prepared.device_inputs.clone();
    // Stage inferred seeds until all kernels have passed presence checks, keeping explicit
    // manifest values authoritative throughout the scan.
    let mut upstream_seeds: Vec<(String, Vec<f32>)> = Vec::new();
    let produced: std::collections::BTreeSet<String> = program
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
        .filter(|resource| {
            matches!(
                resource.buffer.role,
                radix_kir_lower::device_program::BufferRole::Output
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
                resource.buffer.role == radix_kir_lower::device_program::BufferRole::Input
            }) {
                if program_name.version.element_count == 1
                    && !device_inputs.contains_key(&program_name.buffer.name)
                    && !produced.contains(&program_name.buffer.name)
                {
                    upstream_seeds.push((program_name.buffer.name.clone(), vec![1.0]));
                }
            }
        }
        // Only admitted signatures provide the resource contract used by this presence
        // check; signature refusal is left to the device construction/validation boundary.
        if radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            function,
            lowered.validated.validation(),
            &lowered.interner,
        )
        .is_err()
        {
            continue;
        }
        for program_name in kernel.resources.iter().filter(|resource| {
            resource.buffer.role == radix_kir_lower::device_program::BufferRole::Input
        }) {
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
    for (name, values) in upstream_seeds {
        device_inputs.insert(name, values);
    }
    Ok(device_inputs)
}

/// Supply no device payload when runtime support is absent from the binary.
///
/// Always returns `Ok(None)` without inspecting the package or performing I/O. The compiler can
/// still assemble host-only images; this stub does not establish device execution capability.
#[cfg(all(
    any(feature = "run", feature = "mir-clif"),
    not(all(feature = "run", feature = "device-runtime"))
))]
fn device_section_builder(
    _prepared: &radix::program::mir::PreparedPackageMir<'_>,
    _lowered: &radix::module::mir::LoweredMirUnit<'_>,
    _diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(None)
}

/// Analyze and lower a source package for an external-target inspection callback.
///
/// `input` must be an absolute package directory, manifest, or source-file path. The compiler
/// preserves `config.target`, links local imports, and leaves external library calls provider-backed.
/// Concrete CLI planning receives no runtime arguments, so required operands can reject this probe.
/// This is not a persisted-image loader and does not prove an external backend can emit the result.
///
/// Calls `run` once after validation, returning its result unchanged inside `Ok`. Return owned
/// observations in `R`: references into the temporary unit/arenas cannot escape. Preparation can
/// read sources and libraries and evaluate compile-time expressions; it does not execute the entry.
///
/// # Errors
/// Returns analysis, qualification, CLI planning, linking, specialization, lowering, validation,
/// or manifest device-configuration diagnostics before invoking `run`.
///
/// # Panics
/// Panics from the callback or product callbacks propagate without being caught.
#[cfg(any(feature = "run", feature = "mir-clif"))]
pub fn with_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_lowered_package_mir(config, input, &faber_mir_seams(), run)
}

/// Inspect validated source-package MIR with external library bodies linked for interpretation.
///
/// Uses the absolute-path and scoped-callback contract of `with_lowered_package_mir`, but resolves
/// the effective execution target before analysis. CLI planning still receives no runtime arguments.
/// Returns preparation/target diagnostics before `run`; no entry is executed and callback panics
/// propagate. Device-function and companion metadata remain attached to the lent unit.
#[cfg(any(feature = "run", feature = "mir-clif"))]
pub fn with_interpreted_lowered_package_mir<R>(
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

/// Inspect interpreted package lowering without requiring runtime CLI operand values.
///
/// Uses check-only argument records and skips the ordinary execution-contract gate; success proves
/// lowering/validation, not runtime argument validity or backend support. Paths, callback lifetime,
/// file reads, and panic propagation follow `with_interpreted_lowered_package_mir`. Preparation
/// failures return diagnostics without calling `run`.
#[cfg(feature = "run")]
pub(crate) fn with_check_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_check_lowered_package_mir(config, input, &faber_mir_seams(), run)
}

/// Link an analyzed package's explicit test roots and lend validated MIR plus test identities.
///
/// Consumes a target-qualified graph with coherent per-node HIR, arenas, and import facts.
/// `package.roots` must be nonempty; their local import closure and `scope.remap_anchor` are
/// retained. The anchor must name an analyzed node, not necessarily an executable entry.
/// Each requested `(module path, original DefId)` must resolve to one merged MIR function;
/// an empty function request yields an empty map, not an empty program.
///
/// Calls `run` once on success and wraps its result in `Ok`. The map's IDs belong only to the
/// program lent with it; neither borrow may escape in `R`. External library resolution can read
/// files, but this wrapper does not reanalyze package sources, plan CLI values, or invoke tests.
///
/// # Errors
/// Returns existing package errors, execution-contract mismatches, invalid root/anchor scope,
/// linking/lowering/validation failures, or missing/ambiguous requested test identities.
///
/// # Panics
/// Callback and product-callback panics propagate.
#[cfg(feature = "run")]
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

/// Construct a package-MIR diagnostic at `path` with a stable named `issue` argument.
///
/// Preserves the base `mir_diag` code/phase and only constructs data; reporting belongs to callers.
#[cfg(feature = "run")]
pub(crate) fn mir_issue_diag(
    path: &Path,
    issue: &'static str,
    message: impl Into<String>,
) -> Diagnostic {
    mir_diag(path, message).with_arg("issue", issue)
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Run a source package's host entry with kernels dispatched through an in-process session.
///
/// Uses the default single-partition shape and returns the discovery line already printed to
/// stderr, without a newline. The supplied registry must contain the requested runtime; successful
/// admission consumes a runtime from it. No manifest `[device]` table is required. Admission precedes
/// source preparation, so an unavailable explicit device fails before lowering. There is no
/// reference-runner fallback, including when the package has no emittable device kernel.
///
/// The absolute-path/configuration, argument binding, host effects, and exit/panic behavior are
/// those of [`run_package_on_device_session_shaped`]. This wrapper discards measurements on both
/// success and failure; use the shaped API to retain partial failure receipts.
///
/// # Errors
/// Returns admission, source preparation/CLI binding, device-image/module compilation, missing
/// entry/interner, timing-overflow, or runtime diagnostics. Omitted kernels fail by name if called;
/// an image whose offered kernels all refuse yields the unsupported-kernel refusal with the
/// unavailable exit class, whichever stage refuses them; only an image offered no kernel at all
/// returns `E_DEVICE_NONE_ADMITTED`.
pub fn run_package_on_device_session<H: radix_mir_values::Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    host: &mut H,
) -> Result<String, Vec<Diagnostic>> {
    run_package_on_device_session_with_stats(config, input, selection, registry, host, false)
        .map(|run| run.receipt)
}

/// Coverage of runtime-reported launch durations, not a CPU wall-clock measurement.
///
/// Derived from timed/untimed launch counters; a run with no timed launches is `Unavailable`,
/// including a run with no launches at all. This is measurement availability, not device support.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceGpuTiming {
    /// At least one timed launch and no untimed launches were reported.
    PerLaunch,
    /// Both timed and untimed launches were reported.
    Partial,
    /// No timed launch was reported, possibly because no launch occurred.
    Unavailable,
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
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

/// Owned snapshot of device-run wall clocks, session counters, and transfer traffic.
///
/// All `_ns` fields are nanoseconds; counts and byte totals are cumulative for this session.
/// Preparation includes CLI binding/revalidation, and execution includes host interpretation and
/// final device delivery, not just GPU work. Values describe a completed or partially failed run;
/// the carrier itself performs no validation. Zero can mean no measured activity or an interval
/// below the clock's resolution, not necessarily an unavailable measurement.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceRunReceipt {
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

/// Chunked-streaming counters attached to one device run.
#[cfg(feature = "device-runtime")]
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
#[cfg(feature = "device-runtime")]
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
#[cfg(all(feature = "run", feature = "device-runtime"))]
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
    pub class: Option<super::device::DeviceRefusalClass>,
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
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirNotYet {
    /// The kernel's entry.
    pub entry: String,
    /// The form, by name.
    pub form: String,
    /// The KIR refusal class.
    pub class: super::device::DeviceRefusalClass,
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

/// Measurements and discovery text retained after an in-process device run.
///
/// A successful route returns this directly; a recorded runtime failure can carry it inside
/// [`DeviceSessionFailure`]. It is not itself a success token or the entry's exit status.
/// At construction, `device` snapshots `phases`; later public-field mutation need not preserve
/// that agreement.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[derive(Debug)]
pub struct DeviceSessionRun {
    /// Discovery receipt already printed to stderr, without a trailing newline.
    pub receipt: String,
    /// Host-side runner measurements, retained only when requested. `None` does not mean no
    /// execution occurred. Dispatched kernels have no separate host function rows; their
    /// runtime measurements are in `device`. Traced runs return no host meter.
    pub stats: Option<radix_mir_values::RunnerStats>,
    /// The inner phase clocks used to report cold-start stages separately.
    pub phases: DeviceRunPhases,
    /// The per-phase device receipt: admission, preparation, image build,
    /// module compile and execution clocks, runtime counters and transfer
    /// traffic.
    pub device: DeviceRunReceipt,
}

/// Diagnostics and any retained measurements from a failed in-process device run.
///
/// Recorded runtime failures keep the host meter when requested and device counters through the
/// fault. Setup failures have no run snapshot. An admission receipt may already have been printed
/// even when `run` is `None`; reporting and program effects are not rolled back.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[derive(Debug)]
pub struct DeviceSessionFailure {
    /// Preparation/admission diagnostics or the runner's recorded runtime failures.
    pub diagnostics: Vec<Diagnostic>,
    /// Partial outcome for a recorded execution failure; `None` for setup failure or conversion
    /// directly from diagnostics. It does not indicate whether admission printed a receipt.
    pub run: Option<DeviceSessionRun>,
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
impl From<Vec<Diagnostic>> for DeviceSessionFailure {
    fn from(diagnostics: Vec<Diagnostic>) -> Self {
        Self {
            diagnostics,
            run: None,
        }
    }
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Run a default-shaped device session, retaining measurements on success.
///
/// Uses [`run_package_on_device_session_shaped`] with one partition and no explicit CPU worker
/// override. `collect_stats` controls retention of host runner statistics; device phases/counters
/// are retained regardless. The current untraced runner arms its meter even when this flag is
/// false, so the flag does not promise zero measurement overhead. Argument binding, admission,
/// registry mutation, stderr output, host exits, and panic propagation follow the shaped API.
///
/// # Errors
/// Returns the shaped API's diagnostics, discarding any partial measurements on failure.
pub fn run_package_on_device_session_with_stats<H: radix_mir_values::Host + ?Sized>(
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

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Admit a selected device, prepare a source package, and dispatch its kernels in-process.
///
/// `input` must satisfy the compiler's absolute source-package path contract. The registry must
/// already contain suitable runtimes, including a spanning wrapper for multiple partitions;
/// `shape` requests worker/partition counts but does not install such wrappers. CPU workers
/// require an explicit CPU class. Automatic selection considers GPUs, never a CPU fallback.
/// Admission can consume/drop a registry runtime even on failure and prints its receipt on success.
///
/// Preparation reads `host.argumenta()`, resolves the execution analysis target, links libraries,
/// lowers and validates MIR, then binds/revalidates the host entry clone. Device images use the
/// original lowered metadata; the host runner uses the bound clone under dispatch policy.
/// At least one device kernel must be emittable. Other omitted/refused kernels retain named
/// failures if reached, rather than running their reference bodies.
///
/// On success an integer entry return, truncated to `i32`, takes precedence over a recorded
/// constant CLI status and is passed to `host.exit`; absent both, no exit is requested. The host
/// controls whether that returns. Device measurements are always retained; `collect_stats` controls
/// retention of host rows. Execution and toolchain/driver effects are not sandboxed or undone.
///
/// # Errors
/// Returns admission, source/CLI preparation, image/module construction, missing interner/entry,
/// clock-overflow, or runtime diagnostics. Recorded runtime failures include partial receipts;
/// setup errors do not. There is no retry after execution starts.
///
/// # Panics
/// Host and product-callback panics propagate. In particular, a nonreturning `host.exit` prevents
/// the caller from receiving a success receipt.
pub fn run_package_on_device_session_shaped<H: radix_mir_values::Host + ?Sized>(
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
    run_package_with_admitted_session(config, input, admitted, host, collect_stats)
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Wrap an already-opened cluster as a CPU-image session and execute the prepared host entry.
///
/// `admission_started` includes cluster opening; `receipt` is printed only after session creation
/// and timing conversion succeed. Cluster placement/opening belongs to the caller. Preparation,
/// partial-run errors, and host exit behavior follow the ordinary admitted-session route.
pub(crate) fn run_package_on_opened_cluster<H: radix_mir_values::Host + ?Sized>(
    config: &Config,
    input: &Path,
    opened: radix_device_core::registry::OpenedDevice,
    receipt: String,
    admission_started: std::time::Instant,
    host: &mut H,
    collect_stats: bool,
) -> Result<DeviceSessionRun, DeviceSessionFailure> {
    let device = (opened.device.class(), *opened.device.capabilities());
    let min_budget_bytes = opened.min_budget_bytes();
    let partition_count = opened.partition_count();
    let session = radix_device_core::session::DeviceSession::from_opened(opened)
        .map_err(|error| vec![super::host_factory::host_error_diagnostic(&error)])?;
    let admit_ns = elapsed_nanoseconds(admission_started.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "cluster admission duration overflows")])?;
    eprintln!("{receipt}");
    let admitted = AdmittedDeviceSession {
        session,
        backend: super::device::DeviceImageBackend::Cpu,
        receipt,
        admit_ns,
        trace_kernels: false,
        device,
        deterministic_kernels: false,
        providers_none: false,
        stream_chunk_bytes: None,
        min_budget_bytes,
        partition_count,
    };
    run_package_with_admitted_session(config, input, admitted, host, collect_stats)
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Prepare and bind one package after admission, moving the session into the scoped callback.
///
/// Preparation errors become failures with no partial run; recorded runtime failures preserve
/// measurements. The original lowering and its bound validation clone must reach dispatch together.
pub(crate) fn run_package_with_admitted_session<H: radix_mir_values::Host + ?Sized>(
    config: &Config,
    input: &Path,
    mut admitted: AdmittedDeviceSession,
    host: &mut H,
    collect_stats: bool,
) -> Result<DeviceSessionRun, DeviceSessionFailure> {
    admitted.deterministic_kernels = config.deterministic_kernels;
    admitted.providers_none = config.providers_none;
    admitted.stream_chunk_bytes = config.stream_chunk_bytes;
    let receipt = admitted.receipt.clone();
    // WHY: taken here, before the preparation call, so the closure can read
    // the analysis/lowering time before any device work starts.
    let route_start = std::time::Instant::now();
    let outcome = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        config,
        input,
        host,
        &faber_mir_seams(),
        |lowered, validated, exit_code, host, preparation_timing| {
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
                preparation_timing,
            ))
        },
    )?;
    outcome
        .map(|(stats, phases)| DeviceSessionRun::new(receipt.clone(), stats, phases))
        .map_err(|failure| failure.into_session_failure(receipt))
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Try the automatic GPU session route without claiming a kernel-free package.
///
/// Normally prepares/binds once, tests that unit's compute-stage metadata, and executes its
/// argument-bound clone if kernels are declared. Admission happens after preparation, so a
/// kernel-free package neither consumes a registry runtime nor prints a discovery receipt.
/// `Ok(Some(run))` is a completed device run. `Ok(None)` means this route declined: the caller
/// should use its ordinary non-device route, not assume analysis succeeded.
///
/// If bound preparation fails, a separate host-form kernel probe decides whether this route must
/// claim the input. A true answer retries preparation through the explicit automatic session
/// route; false or a probe error yields `Ok(None)` and lets the other route diagnose the input.
/// No failed execution is retried. Automatic admission uses the default shape, considers GPUs,
/// and fails closed rather than selecting the CPU for a declared-kernel package.
///
/// Paths, host arguments/effects, statistics retention, and exit/panic behavior follow
/// [`run_package_on_device_session_shaped`]. The registry may be consumed only once admission occurs.
///
/// # Errors
/// Returns the claimed device route's admission, preparation, image/module, timing, or runtime
/// failures. Recorded runtime failures retain partial receipts; unclaimed preparation failures
/// are deliberately deferred to the caller's fallback route.
pub fn run_package_on_device_session_if_kernels<
    H: radix_mir_values::Host + ?Sized,
    R: RegistrySource,
>(
    config: &Config,
    input: &Path,
    registry: &mut R,
    host: &mut H,
    collect_stats: bool,
) -> Result<Option<DeviceSessionRun>, DeviceSessionFailure> {
    run_package_on_gpu_session_if_kernels(
        config,
        input,
        DeviceSelection::Auto,
        registry,
        host,
        collect_stats,
        CpuDeviceShape::default(),
    )
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Try a GPU session for `selection` (`auto`, `metal` or `cuda`) without claiming a kernel-free
/// package: the same single-preparation route as [`run_package_on_device_session_if_kernels`],
/// for any GPU selection and partition shape.
///
/// Prepares and binds the package once; that unit decides whether kernels are declared and, if
/// so, is the unit the device runs, so a kernel program is analyzed and lowered once however it
/// was selected. Admission happens after preparation: a kernel-free package neither builds the
/// registry (see [`RegistrySource`]) nor opens a device, and an unavailable explicit device is
/// reported after preparation succeeds rather than before it. `Ok(None)` declines.
///
/// A preparation failure is arbitrated by the host-form probe, which an explicit GPU selection
/// answers "claim" on when the probe itself fails (the device route reports the diagnostics) and
/// `auto` answers "decline" (the reference route reports them).
///
/// # Errors
/// As [`run_package_on_device_session_shaped`] for a claimed input.
pub fn run_package_on_gpu_session_if_kernels<
    H: radix_mir_values::Host + ?Sized,
    R: RegistrySource,
>(
    config: &Config,
    input: &Path,
    selection: DeviceSelection,
    registry: &mut R,
    host: &mut H,
    collect_stats: bool,
    shape: CpuDeviceShape,
) -> Result<Option<DeviceSessionRun>, DeviceSessionFailure> {
    // WHY: taken here, before the preparation call, so the closure can read
    // the analysis/lowering time before any device work starts.
    let route_start = std::time::Instant::now();
    let prepared = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        config,
        input,
        host,
        &faber_mir_seams(),
        |lowered, validated, exit_code, host, preparation_timing| {
            let prepare_ns = elapsed_nanoseconds(route_start.elapsed())
                .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
            if !lowered_declares_kernels(lowered) {
                return Ok(Ok(None));
            }
            Ok(run_declared_kernels_on_device_session(
                input,
                selection,
                registry.registry(),
                shape,
                lowered,
                validated,
                exit_code,
                host,
                collect_stats,
                prepare_ns,
                preparation_timing,
                config.stream_chunk_bytes,
            ))
        },
    );
    // The bound preparation can fail before yielding metadata. Reprobe in host form so a
    // device-form refusal cannot make a declared-kernel package silently take reference execution.
    let claim_on_probe_error = selection != DeviceSelection::Auto;
    match prepared {
        Ok(outcome) => outcome,
        Err(_) if package_declares_kernels(config, input).unwrap_or(claim_on_probe_error) => {
            run_package_on_device_session_shaped(
                config,
                input,
                selection,
                registry.registry(),
                host,
                collect_stats,
                shape,
            )
            .map(Some)
        }
        Err(_) => Ok(None),
    }
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Admit and execute after the shared automatic/CPU probe has found compute-stage metadata.
///
/// Borrows matching original-lowering and argument-bound validation carriers. An admission error
/// has no partial run; recorded runtime errors retain measurements. Success is always `Some`, reserving
/// the outer route's `None` for its earlier decline decision.
#[allow(clippy::too_many_arguments)]
fn run_declared_kernels_on_device_session<H: radix_mir_values::Host + ?Sized>(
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
    preparation_timing: radix::program::mir::MirPreparationTiming,
    stream_chunk_bytes: Option<std::num::NonZeroU64>,
) -> Result<Option<DeviceSessionRun>, DeviceSessionFailure> {
    let mut admitted = admit_device_session(input, selection, registry, shape)?;
    admitted.stream_chunk_bytes = stream_chunk_bytes;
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
        preparation_timing,
    )
    .map(|(stats, phases)| Some(DeviceSessionRun::new(receipt.clone(), stats, phases)))
    .map_err(|failure| failure.into_session_failure(receipt))
}

/// Add identity claims only for ordinary image units not already represented by an inferred entry.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) fn identity_kernel_claims(
    program: &radix_mir::MirProgram,
    kernel_ids: impl IntoIterator<Item = radix_mir::MirFunctionId>,
    inferred: &[(radix_mir::MirFunctionId, radix_mir::MirFunctionId)],
) -> Vec<(radix_mir::MirFunctionId, radix_mir::MirFunctionId)> {
    let mut ids = std::collections::BTreeSet::new();
    for id in kernel_ids {
        if inferred
            .iter()
            .any(|(source, variant)| *source == id || *variant == id)
        {
            continue;
        }
        if program.functions.iter().any(|function| {
            function.id == id
                && function.shader_stage != Some(radix_mir::MirKernelShaderStage::Compute)
        }) {
            ids.insert(id);
        }
    }
    ids.into_iter().map(|id| (id, id)).collect()
}

/// Opened session and selected image backend, not yet supplied with a lowered device image.
///
/// `open_device_session` constructs this without printing; reporting admission prints its receipt.
/// Moving the carrier into dispatch transfers session ownership, so it cannot serve another run.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) struct AdmittedDeviceSession {
    /// Owned runtime session; dropped when the dispatcher's ownership is released.
    session: radix_device_core::session::DeviceSession,
    /// Backend selected from admitted class and partition count, not the original request.
    pub(crate) backend: super::device::DeviceImageBackend,
    /// Formatted discovery line without a newline; printing is controlled by the admission route.
    pub(crate) receipt: String,
    /// Time spent opening and admitting the session, in nanoseconds.
    pub(crate) admit_ns: u64,
    /// Whether to capture kernel calls instead of applying successful entry exit handling.
    pub(crate) trace_kernels: bool,
    /// The opened device's class and capabilities, which select the KIR
    /// target its kernels are printed for.
    pub(crate) device: (
        radix_device_core::backend::DeviceClass,
        radix_device_core::discovery::DeviceCapabilities,
    ),
    /// The smallest partition budget of the opened device, in bytes; zero when the device
    /// reports none. The placement policy reads this instead of live session statistics.
    min_budget_bytes: u64,
    /// The number of partitions the opened device spans (at least one).
    pub(crate) partition_count: usize,
    /// Whether the program's kernels are deterministic (`--deterministic`
    /// or `[device] deterministic = true`): bit-reproducible on this target.
    /// Off, they are checked within the tolerance bound.
    pub(crate) deterministic_kernels: bool,
    pub(crate) providers_none: bool,
    /// Configured stream backing limit; `None` keeps streaming admission off.
    pub(crate) stream_chunk_bytes: Option<std::num::NonZeroU64>,
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
impl AdmittedDeviceSession {
    /// Test-only: choose the budget the package-derived placement plan reads, letting a
    /// package test hold the allocator roomy while the policy sees a tight limit.
    #[cfg(test)]
    pub(crate) fn with_placement_budget(mut self, bytes: u64) -> Self {
        self.min_budget_bytes = bytes;
        self
    }

    /// Ask the driver to time every launch on the GPU, as the interpreted device route does when
    /// run statistics were requested. Takes effect for launches encoded after the call; a driver
    /// without timestamp support ignores it.
    pub(crate) fn arm_gpu_timing(&mut self, enabled: bool) {
        self.session.set_gpu_timing(enabled);
    }

    /// Open a validated cluster topology (GPU or CPU) into an `AdmittedDeviceSession` without
    /// printing its discovery receipt.
    pub(crate) fn open_cluster(
        input: &Path,
        config: super::cluster::client::ClusterConfig,
    ) -> Result<Self, Vec<Diagnostic>> {
        use super::host_factory::host_error_diagnostic;
        use std::time::Instant;

        let admit_start = Instant::now();
        let (opened, receipt) = super::cluster::open::open(config)
            .map_err(|error| vec![host_error_diagnostic(&error)])?;
        Self::admit_opened(input, opened, receipt, admit_start)
    }

    pub(crate) fn admit_opened(
        input: &Path,
        opened: radix_device_core::registry::OpenedDevice,
        receipt: String,
        admit_start: std::time::Instant,
    ) -> Result<Self, Vec<Diagnostic>> {
        use super::device::DeviceImageBackend;
        use super::host_factory::host_error_diagnostic;
        use radix_device_core::backend::{DeviceBackend, DeviceClass};
        use radix_device_core::session::DeviceSession;

        let partition_count = opened.partition_count();
        let class = opened.device.class();
        let backend = match class {
            // Spanning dispatch needs explicit lane bounds; the unspanned image cannot express
            // each partition's portion of the logical grid.
            DeviceClass::Backend(DeviceBackend::Metal) if partition_count > 1 => {
                DeviceImageBackend::MetalSpanned
            }
            DeviceClass::Backend(DeviceBackend::Metal) => DeviceImageBackend::Metal,
            // CUDA spanning has the same lane-range requirement even with separate devices.
            DeviceClass::Backend(DeviceBackend::Cuda) if partition_count > 1 => {
                DeviceImageBackend::CudaSpanned
            }
            DeviceClass::Backend(DeviceBackend::Cuda) => DeviceImageBackend::Cuda,
            // AMD spanning is not built: the request is refused before admission, so an admitted
            // AMD session is always one partition and takes the unspanned image.
            DeviceClass::Backend(DeviceBackend::Amd) => DeviceImageBackend::Amd,
            DeviceClass::Cpu => DeviceImageBackend::Cpu,
        };
        let device = (class, *opened.device.capabilities());
        let min_budget_bytes = opened.min_budget_bytes();
        let session = DeviceSession::from_opened(opened)
            .map_err(|error| vec![host_error_diagnostic(&error)])?;
        let admit_ns = elapsed_nanoseconds(admit_start.elapsed())
            .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
        Ok(Self {
            session,
            backend,
            receipt,
            admit_ns,
            trace_kernels: false,
            device,
            deterministic_kernels: false,
            providers_none: false,
            stream_chunk_bytes: None,
            min_budget_bytes,
            partition_count,
        })
    }
}

/// Open the selected device and print its discovery receipt before package preparation.
///
/// Consumes an admitted runtime from `registry`; opening errors can also change the registry.
/// Returns host admission/session/timing diagnostics without attempting reference execution.
#[cfg(all(feature = "run", feature = "device-runtime"))]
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

/// Open a required device session without printing a discovery line, for per-case test setup.
///
/// Uses a derived memory budget and the requested worker/partition shape. Selects the image
/// backend from the admitted class; multi-partition GPU sessions need lane-range images.
/// Admission/session failures and nanosecond overflow return diagnostics; no image is built yet.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) fn open_device_session(
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    cpu: CpuDeviceShape,
) -> Result<AdmittedDeviceSession, Vec<Diagnostic>> {
    use super::host_factory::{discovery_receipt, open_device_selection};
    use radix_device_core::policy::BudgetRequest;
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
    let receipt = discovery_receipt(&opened).render();
    AdmittedDeviceSession::admit_opened(input, opened, receipt, admit_start)
}

/// Detailed host wall clocks and optional trace for an admitted device run.
///
/// Durations are nanoseconds, not GPU time. Admission/preparation clocks and the dispatcher
/// snapshot remain private; `DeviceSessionRun::device` exposes their summary. The snapshot is
/// captured before the dispatcher's last owner drops, including after a recorded runtime failure.
/// Backend emission/PTX clocks subdivide image building but need not sum to its full wall time.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[derive(Debug)]
pub struct DeviceRunPhases {
    /// Successful session-opening wall time, including cluster opening when applicable.
    admit_ns: u64,
    /// Preparation/binding/revalidation wall time before the device image is requested.
    prepare_ns: u64,
    /// Package-analysis wall time from the source package analyzer.
    pub package_analysis_ns: u64,
    /// Qualification, linking, MIR lowering, and MIR validation wall time.
    pub mir_lowering_ns: u64,
    /// Host time spent building the per-kernel device image, in nanoseconds.
    pub image_build_ns: u64,
    /// Host time of the image build spent emitting the backend artifact, in
    /// nanoseconds.
    pub image_emission_ns: u64,
    /// Image-build wall time spent compiling a backend artifact to PTX, in nanoseconds;
    /// zero when no PTX compilation occurs, including Metal, CPU, and KIR-printed PTX images.
    pub image_ptx_compile_ns: u64,
    /// Exclusive source-kernel construction windows; shared work and emission are separate.
    pub image_kernel_construction_ns: std::collections::BTreeMap<String, u64>,
    /// Each retained image entry's origin function source name; entries are per-build IDs.
    pub image_entry_sources: std::collections::BTreeMap<String, String>,
    /// Number of emitted kernel units included in the image build.
    pub image_kernel_count: u64,
    /// Amortized image-build time per emitted kernel unit; shared image work is included.
    pub image_build_ns_per_kernel: u64,
    /// Metal source-to-library compilation wall time within dispatcher setup.
    pub metal_library_compile_ns: u64,
    /// Metal compute-pipeline creation wall time within dispatcher setup; zero for other routes.
    pub metal_pipeline_compile_ns: u64,
    /// Dispatcher setup and session-module compilation wall time, in nanoseconds, including
    /// the resource-layout preparation immediately before construction.
    pub module_compile_ns: u64,
    /// Wall time spent executing the entry, in nanoseconds.
    pub execution_ns: u64,
    /// Runtime/transfer/audit snapshot retained after the live dispatcher is dropped.
    dispatcher: super::device::DispatcherReceipt,
    /// Captured kernel calls for a traced run; `None` means tracing was disabled, whereas an
    /// empty trace means tracing recorded no calls. Capture can itself download tensor data.
    pub kernel_trace: Option<radix_mir_values::kernel_trace::KernelTrace>,
    /// Program-local function ID, source name and observed entries, in ID order; includes zero.
    pub step_counts: Vec<(u32, String, u64)>,
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
impl DeviceRunPhases {
    /// Clone a public summary without consuming phase details or mutating session counters.
    /// No timed launches yields `Unavailable` even when no launches occurred.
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
            host_compile_ns: 0,
            admit_ns: self.admit_ns,
            prepare_ns: self.prepare_ns,
            package_analysis_ns: self.package_analysis_ns,
            mir_lowering_ns: self.mir_lowering_ns,
            image_build_ns: self.image_build_ns,
            image_kernel_construction_ns: self.image_kernel_construction_ns.clone(),
            image_entry_sources: self.image_entry_sources.clone(),
            image_kernel_count: self.image_kernel_count,
            image_build_ns_per_kernel: self.image_build_ns_per_kernel,
            image_emission_ns: self.image_emission_ns,
            image_ptx_compile_ns: self.image_ptx_compile_ns,
            metal_library_compile_ns: self.metal_library_compile_ns,
            metal_pipeline_compile_ns: self.metal_pipeline_compile_ns,
            module_compile_ns: self.module_compile_ns,
            execution_ns: self.execution_ns,
            runtime,
            uploads: self.dispatcher.transfers.uploads,
            downloads: self.dispatcher.transfers.downloads,
            uploaded_bytes: self.dispatcher.transfers.uploaded_bytes,
            device_cleared_bytes: self.dispatcher.transfers.device_cleared_bytes,
            downloaded_bytes: self.dispatcher.transfers.downloaded_bytes,
            host_encode_ns: self.dispatcher.host_encode_ns,
            launch_plan_ns: self.dispatcher.launch_plan_ns,
            launch_submit_ns: self.dispatcher.launch_submit_ns,
            host_blocked_ns: self.dispatcher.host_blocked_ns,
            transfer_write_api_ns: self.dispatcher.transfer_timing.write_api_ns,
            transfer_read_api_ns: self.dispatcher.transfer_timing.read_api_ns,
            cuda_driver_module_load_ns: self.dispatcher.driver_module_load_ns,
            model_upload_ns: self.dispatcher.transfer_timing.first_use_write_api_ns,
            model_bytes_uploaded: self.dispatcher.transfers.first_use_bytes,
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
                    detail: Some(class.detail()),
                })
                .collect(),
            kir_launches: kir_launches(&self.dispatcher),
            kir_not_yet: kir_not_yet(&self.dispatcher),
            kir_stage_launches: self.dispatcher.kir_stage_launches,
            old_path: old_path(&self.dispatcher),
            stream: self.dispatcher.stream.clone(),
        }
    }
}

/// The KIR launch rows of a dispatcher receipt.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) fn kir_launches(receipt: &super::device::DispatcherReceipt) -> Vec<KirLaunch> {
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
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) fn old_path(receipt: &super::device::DispatcherReceipt) -> Vec<OldPathLaunch> {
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
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) fn kir_not_yet(receipt: &super::device::DispatcherReceipt) -> Vec<KirNotYet> {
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

/// Credit each printed KIR stage entry to the source of the unit that owns it.
///
/// A KIR unit prints its own stage symbols (`{entry}.combine` and so on), and the runtime records
/// spans under those printed names rather than the image's entry spellings. The owning unit is
/// read from the caller's map, never inferred from the stage spelling.
pub(crate) fn add_stage_sources<'a, S>(
    sources: &mut std::collections::BTreeMap<String, String>,
    units: impl Iterator<Item = (&'a String, S)>,
) where
    S: Iterator<Item = &'a str>,
{
    for (unit, stages) in units {
        let Some(source) = sources.get(unit).cloned() else {
            continue;
        };
        for stage in stages {
            sources
                .entry(stage.to_owned())
                .or_insert_with(|| source.clone());
        }
    }
}

/// Shared live dispatcher plus setup clocks for exactly one coherent lowered unit.
///
/// The runner's residency hook shares this ownership; image-build and module-compile clocks are
/// kept outside execution time. Dropping all owners releases this session's resources.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) struct SessionDispatcher {
    pub(crate) dispatcher: std::rc::Rc<std::cell::RefCell<super::device::SessionKernelDispatcher>>,
    pub(crate) step_ids: Vec<radix_mir::MirFunctionId>,
    pub(crate) image_build_ns: u64,
    pub(crate) image_timing: super::device::DeviceImageTiming,
    pub(crate) image_entry_sources: std::collections::BTreeMap<String, String>,
    pub(crate) image_kernel_count: u64,
    pub(crate) metal_library_compile_ns: u64,
    pub(crate) metal_pipeline_compile_ns: u64,
    pub(crate) module_compile_ns: u64,
}

/// Build/install an image and transfer the admitted session into its kernel dispatcher.
///
/// `lowered` supplies original functions, companions, and device metadata; `validated` is the
/// matching host program/context, optionally argument-bound, with consistent function/type/symbol
/// identities. Test-case dispatch may instead use the original validated program unchanged.
/// Extracts image metadata before consuming its kernel/artifact fields, then installs all resource,
/// placement, fault, and inferred-entry facts on the dispatcher before any entry can execute.
/// CPU images are registered in the process-wide lane engine before module-token compilation.
///
/// # Errors
/// Returns toolchain/image, interner, module-compile, or timing diagnostics. Kernels the device
/// refused at admission yield the unsupported-kernel refusal with the unavailable exit class, the
/// same refusal the KIR launch reports; an image offered no kernel at all yields
/// `E_DEVICE_NONE_ADMITTED`. Omitted kernels fail by name if called. Setup can mutate shared CPU
/// image state and does not undo that installation on later failure.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) fn session_dispatcher(
    input: &Path,
    admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
) -> Result<SessionDispatcher, Vec<Diagnostic>> {
    use super::device::{SessionKernelDispatcher, device_image_for_lowered_in};
    use super::host_factory::host_error_diagnostic;
    use std::time::Instant;

    /// Resolve each distinct struct resource element's row layout from the validation context.
    /// Failed layouts are omitted, leaving unsupported records to the dispatcher's refusal path;
    /// this cache is keyed by this unit's semantic types, not portable layout identities.
    fn record_layouts(
        units: &[radix_kir_lower::KernelUnit],
        validation: &radix_mir::MirValidationContext<'_>,
    ) -> std::collections::HashMap<
        radix_types::TypeId,
        std::sync::Arc<radix_mir_values::dense::RecordLayout>,
    > {
        let types = validation.types.as_table();
        let mut records = std::collections::HashMap::new();
        for resource in units.iter().flat_map(|unit| &unit.resources) {
            let ty = resource.version.element_ty.semantic_id();
            if matches!(types.get(ty), radix_types::Type::Struct(_))
                && !records.contains_key(&ty)
                && let Ok(layout) = radix_mir_values::dense::RecordLayout::resolve(ty, validation)
            {
                records.insert(ty, std::sync::Arc::new(layout));
            }
        }
        records
    }

    let AdmittedDeviceSession {
        session,
        backend,
        device,
        deterministic_kernels,
        providers_none,
        stream_chunk_bytes,
        min_budget_bytes,
        partition_count,
        ..
    } = admitted;
    let stream_enabled = stream_chunk_bytes.is_some();
    // A streamed launch cuts one lane range into chunks, so its class must state
    // the lane window even when the session has a single partition. The plain
    // image lowers lane grids without that window, which leaves the call on the
    // ordinary path with `lane_range_absent`.
    let backend = match backend {
        super::device::DeviceImageBackend::Metal if stream_enabled => {
            super::device::DeviceImageBackend::MetalSpanned
        }
        super::device::DeviceImageBackend::Cuda if stream_enabled => {
            super::device::DeviceImageBackend::CudaSpanned
        }
        backend => backend,
    };
    let image_start = Instant::now();
    let cuda = matches!(
        backend,
        super::device::DeviceImageBackend::Cuda | super::device::DeviceImageBackend::CudaSpanned
    );
    let amd = backend == super::device::DeviceImageBackend::Amd;
    // Pointer-backed CUDA and AMD entries use the arena; CUDA KIR entries
    // override this before resource binding because their printed ABI is inline.
    let pointer_abi = cuda || amd;
    let gpu_library = if cuda {
        super::resolve_cuda_libdevice(input).map_err(|diagnostic| vec![*diagnostic])?
    } else if amd {
        super::resolve_amd_device_libs(input).map_err(|diagnostic| vec![*diagnostic])?
    } else {
        None
    };
    // The image decides which kernels KIR owns, and the session builds them: both under the
    // program's determinism, so a kernel the image leaves to KIR is one the session prints.
    let determinism = if deterministic_kernels {
        radix_kir::Determinism::Deterministic
    } else {
        radix_kir::Determinism::Bounded
    };
    let (mut image, omitted, image_timing, step_ids) =
        device_image_for_lowered_in(lowered, backend, gpu_library.as_deref(), determinism)
            .map_err(|mut diagnostics| {
                super::device::attach_dependency_cycle_locations(&mut diagnostics, input);
                diagnostics
            })?;
    let image_build_ns = elapsed_nanoseconds(image_start.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
    let mut image_entry_sources = image.entry_sources.clone();
    if image.kernels.is_empty() {
        // Name each refused kernel's width at its source line when the entry
        // is readable, so a target refusal is by name and never a narrowing.
        let reasons = omitted
            .iter()
            .map(|(id, reason)| {
                let location = lowered
                    .device_function_metadata
                    .get(id)
                    .and_then(|row| row.width_refusal)
                    .and_then(|refusal| super::device::width_refusal_location(input, refusal));
                match location {
                    Some(at) => format!("{reason} ({at})"),
                    None => reason.clone(),
                }
            })
            .collect::<Vec<_>>()
            .join("; ");
        // Auto stays GPU-only for a program its GPU backends refuse (ruling
        // 2026-10-31, device limits 1): name the explicit CPU routes in the
        // refusal itself, in every rendering mode.
        let gpu_refused_widths = !pointer_abi
            && omitted
                .iter()
                .any(|(_, reason)| reason.contains(super::device::TARGET_REQUIREMENTS_ISSUE));
        let detail = if gpu_refused_widths {
            format!(
                "{reasons}; pass `--device cpu` (or set `[device] device = \"cpu\"` in the \
manifest) to run these kernels natively on the CPU device"
            )
        } else {
            reasons
        };
        // Kernels that were offered and each refused are an unsupported-kernel capability refusal
        // (`EX_DATAERR`, 65), named by its reasons. Only an image that was offered nothing, and so
        // has no reason to name, is reported as no kernel admitted (`EX_UNAVAILABLE`, 69). A GPU
        // width refusal keeps its `--device cpu` advice.
        let (code, exit_class) = if omitted.is_empty() {
            (
                "E_DEVICE_NONE_ADMITTED",
                crate::exit_status::CLASS_UNAVAILABLE,
            )
        } else {
            ("E_DEVICE_UNSUPPORTED", crate::exit_status::CLASS_DATA_ERROR)
        };
        let mut diagnostic = mir_issue_diag(
            input,
            code,
            format!("no kernel of this package lowers to the device: {detail}"),
        )
        .with_arg("code", code.to_owned())
        .with_arg("detail", detail.clone())
        .with_arg(crate::exit_status::CLASS_ARG, exit_class);
        if matches!(
            code,
            "E_DEVICE_UNSUPPORTED" | "E_DEVICE_UNSUPPORTED_not_yet"
        ) {
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .ok_or_else(|| vec![mir_diag(input, "device run requires interner context")])?;
            for (id, _) in &omitted {
                let name = validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| function.id == *id)
                    .and_then(|function| function.name)
                    .map_or_else(
                        || id.0.to_string(),
                        |symbol| interner.resolve(symbol).to_owned(),
                    );
                diagnostic = diagnostic.with_arg("kernel", name);
            }
        }
        if gpu_refused_widths {
            diagnostic = diagnostic.with_help(
                "this package's kernels are refused by the selected GPU device; pass \
`--device cpu` (or set `[device] device = \"cpu\"` in the manifest) to run them natively \
on the CPU device",
            );
        }
        return Err(vec![diagnostic]);
    }
    // Owned slabs run on spanned Metal and CUDA backends. The plan lays out only
    // the roles the spanning runtime can launch, so it must read the image before
    // the dispatcher takes its parts.
    let placement_target = match backend {
        super::device::DeviceImageBackend::CudaSpanned => Some(radix_kir::Target::nvptx_sm80()),
        super::device::DeviceImageBackend::MetalSpanned => Some(radix_kir::Target::metal()),
        _ => None,
    };
    let placement = placement_target.map(|target| {
        // The launch is KIR's: each kernel's span is the one its class programs state.
        super::device::placement_plan(
            lowered,
            &image,
            super::device::SlabRole::launchable,
            Some(&target),
            super::device::PlacementLimits {
                min_budget: (min_budget_bytes > 0).then_some(min_budget_bytes),
                partitions: partition_count as u64,
            },
        )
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
    #[cfg(all(feature = "device", feature = "mir-clif"))]
    let mut cpu_kir_units: Option<super::device::KirRowUnits> = None;
    if let Some(cpu) = &image.cpu {
        // The CPU device launches only through KIR: every kernel the recipes take is printed for
        // the Cranelift target and compiled into the image here, so the refusal checks below see
        // it served. A kernel no recipe takes is refused by name (`refused_kernels`).
        #[cfg(all(feature = "device", feature = "mir-clif"))]
        {
            let units: Vec<radix_kir_lower::KernelUnit> =
                image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let mut sink = super::device::ModuleSink::cpu(cpu.artifact());
            let mut kir_units = super::device::kir_session_units(
                super::device::KirProgram {
                    units: &units,
                    emissions: &image.emissions,
                    functions: &validated.program().functions,
                    validation: lowered.validated.validation(),
                    metadata: &lowered.device_function_metadata,
                },
                super::device::KirSelection {
                    providers_none,
                    determinism: if deterministic_kernels {
                        radix_kir::Determinism::Deterministic
                    } else {
                        radix_kir::Determinism::Bounded
                    },
                    device: device.clone(),
                    // CPU KIR execution does not yet support private streaming windows.
                    // Keep lane grids unspanned so streaming requests fall back safely.
                    spanned: false,
                    gpu_library: None,
                },
                &mut sink,
            )
            .map_err(|message| vec![mir_diag(input, message)])?;
            let (modules, table) = sink
                .finish_cpu(&kir_units.units, &kir_units.gather_sites)
                .map_err(|message| vec![mir_diag(input, message)])?;
            kir_units.modules = modules;
            add_stage_sources(
                &mut image_entry_sources,
                kir_units.units.iter().map(|(unit, printed)| {
                    (
                        unit,
                        printed.classes.iter().flat_map(|(record, _)| {
                            record.stages.iter().map(|stage| stage.entry.as_str())
                        }),
                    )
                }),
            );
            kir_units.cpu_image = Some(std::sync::Arc::clone(cpu));
            cpu.install_kir(table)
                .map_err(|message| vec![mir_diag(input, message)])?;
            cpu_kir_units = Some(kir_units);
        }
        // Without the Cranelift printer the CPU has no KIR stage and no native body to run:
        // every kernel is refused by name before the session runs (operator rule, 2026-11-10).
        #[cfg(not(feature = "mir-clif"))]
        {
            let refused: Vec<Diagnostic> = cpu
                .interpreted_kernels()
                .iter()
                .map(|(kernel, reason)| {
                    crate::engine_route::lane_interpreter_diagnostic(kernel, reason)
                })
                .collect();
            if !refused.is_empty() {
                return Err(refused);
            }
        }
        super::device::CpuLaneEngine::shared().install(cpu);
    }
    let extents = image.extents;
    let empty_reductions = image.empty_reductions;
    let result_layouts = image.result_layouts;
    let genus_layouts = image.genus_layouts;
    let resource_sources = image.resource_sources;
    let fault_sites = image.fault_sites;
    let backward = std::mem::take(&mut image.backward);
    let param_buffers = std::mem::take(&mut image.param_buffers);
    let mut_params = std::mem::take(&mut image.mut_params);
    let return_shapes = std::mem::take(&mut image.return_shapes);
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
    let read_maps = std::mem::take(&mut image.read_maps);
    let identity_sums = std::mem::take(&mut image.identity_sums);
    let emissions = std::mem::take(&mut image.emissions);
    let kir_owned = std::mem::take(&mut image.kir_owned);
    let units: Vec<radix_kir_lower::KernelUnit> =
        image.kernels.into_iter().map(|(_, unit)| unit).collect();
    // Row kernels whose launch KIR owns: printed for the opened device's
    // target, one module per class (launch ownership, design unit 5). A row
    // kernel KIR cannot launch is refused by name; the session still opens.
    #[cfg(all(
        feature = "device",
        any(
            feature = "mir-metal",
            feature = "kir-amdgcn",
            feature = "kir-amdgcn-direct",
            feature = "kir-ptx"
        )
    ))]
    let kir_units = if matches!(
        backend,
        super::device::DeviceImageBackend::Metal
            | super::device::DeviceImageBackend::MetalSpanned
            | super::device::DeviceImageBackend::Cuda
            | super::device::DeviceImageBackend::CudaSpanned
            | super::device::DeviceImageBackend::Amd
    ) {
        // Every KIR kernel of the session (rows, GEMVs, scans, lanes) prints into
        // one sink: all Metal kernels are one library.
        let mut sink = super::device::ModuleSink::default();
        let mut kir_units = super::device::kir_session_units(
            super::device::KirProgram {
                units: &units,
                emissions: &emissions,
                functions: &validated.program().functions,
                validation: validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            super::device::KirSelection {
                providers_none,
                determinism,
                device,
                // User lane kernels launch through KIR on Metal and CUDA
                // (design unit 9b); a spanned image lowers each lane grid with
                // the partition's lane window as a stated launch parameter.
                spanned: matches!(
                    backend,
                    super::device::DeviceImageBackend::MetalSpanned
                        | super::device::DeviceImageBackend::CudaSpanned
                ),
                gpu_library: gpu_library.as_deref(),
            },
            &mut sink,
        )
        .map_err(|message| vec![mir_diag(input, message)])?;
        // A kernel the image left to KIR (no body in the artifact) that this
        // device does not launch through KIR is refused by name: there is no
        // older body to run. A CUDA image and the spanned Metal image own every kernel, and the
        // session refuses each one KIR printed no class program for, with the reason its
        // old-path row carries.
        if !matches!(
            backend,
            super::device::DeviceImageBackend::Cuda
                | super::device::DeviceImageBackend::CudaSpanned
                | super::device::DeviceImageBackend::Amd
                | super::device::DeviceImageBackend::MetalSpanned
        ) {
            super::device::refuse_unlaunched_kir_owned(&mut kir_units, &units, &kir_owned);
        }
        (kir_units.modules, kir_units.isolated) = sink.finish();
        add_stage_sources(
            &mut image_entry_sources,
            kir_units.units.iter().map(|(unit, printed)| {
                (
                    unit,
                    printed.classes.iter().flat_map(|(record, _)| {
                        record.stages.iter().map(|stage| stage.entry.as_str())
                    }),
                )
            }),
        );
        Some(kir_units)
    } else {
        None
    };
    #[cfg(not(all(
        feature = "device",
        any(
            feature = "mir-metal",
            feature = "kir-amdgcn",
            feature = "kir-amdgcn-direct",
            feature = "kir-ptx"
        )
    )))]
    drop((
        device,
        emissions,
        gpu_library,
        deterministic_kernels,
        providers_none,
    ));
    let image_kernel_ids: Vec<_> = units.iter().map(|unit| unit.function).collect();
    let image_kernel_count = u64::try_from(units.len()).unwrap_or(u64::MAX);
    let dispatcher_start = Instant::now();
    // Tensor records bind as typed row bytes, so their layout must come from the matching
    // validation context rather than being guessed from buffer size or source names.
    let records = record_layouts(&units, validated.validation());
    let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
        session,
        image.artifact,
        units,
        &kir_owned,
        validated.validation().types.as_table(),
        records,
    )
    .map_err(|error| vec![host_error_diagnostic(&error)])?;
    // Emission may omit/refuse only some kernels. Keep their source-facing names so reaching
    // such a call fails explicitly instead of treating it as an undispatched host function.
    dispatcher.borrow_mut().set_omissions(omissions);
    dispatcher.borrow_mut().set_prelaunch_checks(
        lowered
            .device_function_metadata
            .iter()
            .filter_map(|(function, row)| row.prelaunch.map(|prelaunch| (*function, prelaunch))),
    );
    dispatcher.borrow_mut().set_refusals(refusals);
    dispatcher.borrow_mut().set_result_buffers(
        result_buffers
            .into_iter()
            .map(|(function, row)| (function, row.into_iter().map(|id| id.0).collect()))
            .collect(),
    );
    dispatcher.borrow_mut().set_mut_params(mut_params);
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
    dispatcher.borrow_mut().set_scalars_by_buffer(pointer_abi);
    dispatcher.borrow_mut().set_cuda_kir_inline(cuda);
    dispatcher
        .borrow_mut()
        .set_streaming(stream_chunk_bytes, partition_count);
    dispatcher.borrow_mut().set_extents(extents);
    dispatcher
        .borrow_mut()
        .set_empty_reductions(empty_reductions);
    dispatcher.borrow_mut().set_result_layouts(result_layouts);
    dispatcher.borrow_mut().set_return_shapes(return_shapes);
    dispatcher.borrow_mut().set_write_maps(write_maps);
    dispatcher
        .borrow_mut()
        .set_partition_facts(read_maps, identity_sums);
    #[cfg(all(
        feature = "device",
        any(
            feature = "mir-metal",
            feature = "kir-amdgcn",
            feature = "kir-amdgcn-direct",
            feature = "kir-ptx"
        )
    ))]
    if let Some(kir_units) = kir_units {
        dispatcher.borrow_mut().set_kir_units(kir_units);
    }
    #[cfg(all(feature = "device", feature = "mir-clif"))]
    if let Some(units) = cpu_kir_units {
        dispatcher.borrow_mut().set_kir_units(units);
    }
    // KIR class modules compile at their first selection, so this clock covers the artifact
    // module (when the image has one) and the dispatcher's construction, not those modules.
    let (metal_library_compile_ns, metal_pipeline_compile_ns) =
        dispatcher.borrow().module_compile_timing();
    let module_compile_ns = elapsed_nanoseconds(dispatcher_start.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
    // Metal, CUDA, AMD and the CPU launch only through KIR: a reachable kernel they cannot launch
    // refuses the run here, before any launch, rather than at its first call.
    if matches!(
        backend,
        super::device::DeviceImageBackend::Metal
            | super::device::DeviceImageBackend::MetalSpanned
            | super::device::DeviceImageBackend::Cuda
            | super::device::DeviceImageBackend::CudaSpanned
            | super::device::DeviceImageBackend::Amd
            | super::device::DeviceImageBackend::Cpu
    ) {
        let refused = dispatcher.borrow().refused_kernels().clone();
        let diagnostics = kir_only_kernel_refusals(input, lowered, validated, interner, &refused);
        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }
    }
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
    let mut claims: Vec<_> = lowered
        .device_function_metadata
        .iter()
        .filter_map(|(variant, row)| {
            (row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry)
                .then_some((row.identity.parent, *variant))
        })
        .collect();
    claims.extend(identity_kernel_claims(
        validated.program(),
        image_kernel_ids,
        &claims,
    ));
    dispatcher.borrow_mut().set_inferred_entries(claims);
    super::device::install_fault_sites(&fault_sites, |entry, sites| {
        dispatcher.borrow_mut().set_fault_sites(entry, sites);
    });
    dispatcher
        .borrow_mut()
        .set_genus_layouts(genus_layouts, interner.clone());
    dispatcher
        .borrow_mut()
        .set_resource_sources(resource_sources);
    Ok(SessionDispatcher {
        dispatcher,
        step_ids,
        image_build_ns,
        image_timing,
        image_entry_sources,
        image_kernel_count,
        metal_library_compile_ns,
        metal_pipeline_compile_ns,
        module_compile_ns,
    })
}

/// The admission refusal of every reachable kernel a Metal, CUDA, AMD or CPU session cannot launch, each naming
/// the kernel and carrying the reason its call would fail with (exit 69, unavailable).
///
/// A kernel the entry cannot reach does not refuse the run: reachability follows the host call
/// graph from the explicit entry, and a source function whose inferred variant is the refused
/// kernel counts as reaching it. Without the `mir-clif` call-graph walk every refused kernel
/// counts.
#[cfg(all(feature = "run", feature = "device-runtime"))]
fn kir_only_kernel_refusals(
    input: &Path,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    refused: &std::collections::BTreeMap<radix_mir::MirFunctionId, String>,
) -> Vec<Diagnostic> {
    if refused.is_empty() {
        return Vec::new();
    }
    #[cfg(feature = "mir-clif")]
    let reachable: Option<std::collections::HashSet<radix_mir::MirFunctionId>> = {
        let names = radix_mir::names::MirNames::new(
            validated.program(),
            validated.validation().types.as_table(),
            interner,
        );
        names.explicit_entry_function().map(|entry| {
            let reached =
                radix_mir_clif::capability::reachable_from(validated.program(), Some(entry.id));
            let mut reached: std::collections::HashSet<_> = reached.into_iter().collect();
            // A call to the source function dispatches its inferred variant.
            for (variant, row) in &lowered.device_function_metadata {
                if row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry
                    && reached.contains(&row.identity.parent)
                {
                    reached.insert(*variant);
                }
            }
            reached
        })
    };
    #[cfg(not(feature = "mir-clif"))]
    let reachable: Option<std::collections::HashSet<radix_mir::MirFunctionId>> = None;
    refused
        .iter()
        .filter(|(id, _)| {
            reachable
                .as_ref()
                .is_none_or(|reached| reached.contains(id))
        })
        .map(|(id, reason)| {
            let name = validated
                .program()
                .functions
                .iter()
                .find(|function| function.id == *id)
                .and_then(|function| function.name)
                .map_or_else(|| id.0.to_string(), |s| interner.resolve(s).to_owned());
            // The reason names the device entry; the source function is named beside it.
            let message = format!("{reason} (source function `{name}`)");
            mir_issue_diag(input, "E_DEVICE_UNSUPPORTED", message.clone())
                .with_arg("code", "E_DEVICE_UNSUPPORTED".to_owned())
                .with_arg("kernel", name)
                .with_arg("refusal", "kir_only".to_owned())
                .with_arg("reason", reason.clone())
                .with_arg("detail", message)
                .with_arg(
                    crate::exit_status::CLASS_ARG,
                    crate::exit_status::CLASS_DATA_ERROR,
                )
        })
        .collect()
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Dispatch the argument-bound host entry using an image built from the matching lowered unit.
///
/// Callers must preserve identity coherence between `lowered` and `validated`; these are not
/// independently interchangeable analyses. Resolves the explicit entry, executes under dispatch
/// policy without a step budget/deadline, and snapshots the dispatcher before successful exit
/// handling. An integer return truncated to `i32` takes precedence over `exit_code`; `None` leaves
/// no constant fallback. Traced runs retain captures but skip exit handling and host-meter output.
/// `collect_stats` controls retention, not whether the untraced runner arms its meter.
///
/// # Errors
/// Setup/timing failures return diagnostics without partial measurements. Recorded runtime errors
/// return host statistics when requested and phase/counter snapshots. Host panics/exits are not
/// caught; program/device effects before failure are not undone.
pub(crate) fn run_admitted_device_session<H: radix_mir_values::Host + ?Sized>(
    input: &Path,
    mut admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    host: &mut H,
    collect_stats: bool,
    prepare_ns: u64,
    preparation_timing: radix::program::mir::MirPreparationTiming,
) -> Result<(Option<radix_mir_values::RunnerStats>, DeviceRunPhases), DeviceRunFailure> {
    let admit_ns = admitted.admit_ns;
    let trace_kernels = admitted.trace_kernels;
    // Per-launch device timing is reported only in run statistics, and it
    // slows every host observation point; ask for it only when it is wanted.
    admitted.session.set_gpu_timing(collect_stats);
    let built = session_dispatcher(input, admitted, lowered, validated)?;
    run_dispatched_device_session(
        input,
        &built,
        admit_ns,
        trace_kernels,
        lowered,
        validated,
        exit_code,
        host,
        collect_stats,
        prepare_ns,
        preparation_timing,
    )
}

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Dispatch the argument-bound host entry over a dispatcher that is already built.
///
/// This is the second half of [`run_admitted_device_session`], split out so a caller that built
/// the dispatcher for another purpose (the JIT host attempt, which may decline) can run the
/// interpreter over that same prepared unit and live dispatcher instead of preparing and building
/// again. A reusable owner passes the same dispatcher for every request; non-Copy setup facts are
/// cloned per observation. `admit_ns` and `trace_kernels` are the admitted session's own facts;
/// the dispatcher already owns the session, so GPU timing was fixed when it was built.
///
/// # Errors
/// As [`run_admitted_device_session`], less admission and image construction, which already ran.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dispatched_device_session<H: radix_mir_values::Host + ?Sized>(
    input: &Path,
    built: &SessionDispatcher,
    admit_ns: u64,
    trace_kernels: bool,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
    exit_code: Option<i32>,
    host: &mut H,
    collect_stats: bool,
    prepare_ns: u64,
    preparation_timing: radix::program::mir::MirPreparationTiming,
) -> Result<(Option<radix_mir_values::RunnerStats>, DeviceRunPhases), DeviceRunFailure> {
    use std::time::Instant;

    let image_build_ns = built.image_build_ns;
    let image_timing = built.image_timing.clone();
    let image_entry_sources = built.image_entry_sources.clone();
    let image_kernel_count = built.image_kernel_count;
    let metal_library_compile_ns = built.metal_library_compile_ns;
    let metal_pipeline_compile_ns = built.metal_pipeline_compile_ns;
    let module_compile_ns = built.module_compile_ns;
    let dispatcher = built.dispatcher.clone();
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
    let hook: radix_mir_values::kernel_dispatch::ResidencyHook = dispatcher.clone();
    let runner_diagnostics = |errors: Vec<radix_mir_values::RunnerError>| {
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
                let detail = error.message.clone();
                let diagnostic = mir_diag(input, error.message)
                    .with_arg("issue", issue)
                    .with_arg("code", error.issue)
                    .with_arg("detail", detail)
                    .with_arg("exit_status", exit_status);
                // Runner facts have owned names, while diagnostic template keys
                // are static. Preserve them as an explicit JSON fact array.
                diagnostic.with_arg("runtime_facts", serde_json::json!(error.args).to_string())
            })
            .collect::<Vec<_>>()
    };
    // Use the evaluated integer entry return before the planned constant status: a dynamic
    // exit cannot be recovered from the plan alone. Both statistics-retaining and discarding
    // calls need the returned value; only a non-integer entry result uses the constant fallback.
    let execution_start = Instant::now();
    let inferred_candidates = lowered
        .device_function_metadata
        .values()
        .filter(|row| row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry)
        .map(|row| row.identity.parent)
        .collect::<Vec<_>>();
    let outcome = radix_mir_interpreter::run_function_with_designated_counts(
        validated,
        entry,
        host,
        &hook,
        trace_kernels,
        &inferred_candidates,
        &built.step_ids,
    )
    .map_err(runner_diagnostics)?;
    let execution_ns = elapsed_nanoseconds(execution_start.elapsed())
        .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
    // Snapshot before host exit handling can prevent a normal return, and while the
    // dispatcher still owns the live counters. Keep the same snapshot on recorded runtime
    // failure so reporting never has to rerun the entry to recover its measurements.
    let dispatcher_receipt = dispatcher.borrow().receipt();
    let phases = DeviceRunPhases {
        admit_ns,
        prepare_ns,
        package_analysis_ns: preparation_timing.package_analysis_ns,
        mir_lowering_ns: preparation_timing.mir_lowering_ns,
        image_build_ns,
        image_emission_ns: image_timing.emission_ns,
        image_kernel_construction_ns: image_timing.kernel_construction_ns,
        image_entry_sources,
        image_ptx_compile_ns: image_timing.ptx_compile_ns,
        image_kernel_count,
        image_build_ns_per_kernel: if image_kernel_count == 0 {
            0
        } else {
            image_build_ns / image_kernel_count
        },
        metal_library_compile_ns,
        metal_pipeline_compile_ns,
        module_compile_ns,
        execution_ns,
        dispatcher: dispatcher_receipt,
        kernel_trace: outcome.kernel_trace.clone(),
        step_counts: outcome
            .designated_counts
            .iter()
            .map(|(id, count)| {
                let name = validated
                    .function_by_id(*id)
                    .and_then(|f| f.name)
                    .map_or_else(
                        || id.0.to_string(),
                        |name| interner.resolve(name).to_owned(),
                    );
                (id.0, name, *count)
            })
            .collect(),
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
    if let Some(radix_mir_values::Value::Int(code)) = outcome.return_value {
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

/// Internal execution failure retaining measurements only after a recorded runtime error.
///
/// Converting setup diagnostics uses `partial == None`; a returned runner outcome with errors
/// retains its clocks and optional requested meter. Host panics/exits bypass this carrier.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) struct DeviceRunFailure {
    /// Setup diagnostics or converted runtime errors, ready for product reporting.
    pub(crate) diagnostics: Vec<Diagnostic>,
    /// Retained execution snapshot; the inner `None` means host statistics were not requested.
    partial: Option<(Option<radix_mir_values::RunnerStats>, DeviceRunPhases)>,
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
impl From<Vec<Diagnostic>> for DeviceRunFailure {
    fn from(diagnostics: Vec<Diagnostic>) -> Self {
        Self {
            diagnostics,
            partial: None,
        }
    }
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
impl DeviceRunFailure {
    /// Attach the already-reported discovery text only when a partial run snapshot exists.
    fn into_session_failure(self, receipt: String) -> DeviceSessionFailure {
        DeviceSessionFailure {
            diagnostics: self.diagnostics,
            run: self
                .partial
                .map(|(stats, phases)| DeviceSessionRun::new(receipt, stats, phases)),
        }
    }
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
impl DeviceSessionRun {
    /// Snapshot the public receipt while retaining the more detailed phase clocks and trace.
    fn new(
        receipt: String,
        stats: Option<radix_mir_values::RunnerStats>,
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

/// Probe whether host-form package MIR contains a compute-stage function.
///
/// Clones `config` with host-kernel lowering so a device-form refusal does not by itself erase
/// the declaration answer. The interpreted probe resolves the effective target, links libraries,
/// and reads/lower-validates the package without executing it; `input` must be absolute. Concrete
/// CLI planning receives no arguments. True describes retained `shader_stage` metadata, not a
/// reachable kernel call, emittable image, available device, or completed execution.
///
/// # Errors
/// Returns host-form target/preparation/CLI/link/lowering/validation or device-configuration
/// diagnostics. Front-end acceptance alone does not guarantee this probe can lower the package.
#[cfg(feature = "run")]
pub fn package_declares_kernels(config: &Config, input: &Path) -> Result<bool, Vec<Diagnostic>> {
    let host_form = config.clone().with_host_kernels();
    with_interpreted_lowered_package_mir(&host_form, input, lowered_declares_kernels)
}

/// Whether a lowered unit contains a compute-shader function. The lowered
/// `shader_stage` is the one authority for "declares a kernel"; no attribute
/// scan answers it.
#[cfg(feature = "run")]
pub(crate) fn lowered_declares_kernels(lowered: &radix::module::mir::LoweredMirUnit<'_>) -> bool {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .any(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
}

/// Construct a registry containing one CPU runtime over the process-wide lane engine.
///
/// `workers` is a total budget shared by all logical partitions. `None` uses half the available
/// parallelism, at least one; conversion to platform `usize` saturates if needed. Construction
/// registers the runtime but does not open a session or build an image. Automatic GPU admission
/// does not consider this CPU class; use an explicit CPU selection.
#[cfg(all(feature = "run", feature = "device-runtime"))]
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

#[cfg(all(feature = "interpreter", feature = "device-runtime"))]
/// Try a CPU device session with one shared worker budget across logical partitions.
///
/// This is device dispatch through CPU lane execution, not the sequential reference route.
/// Absent `cpu.workers`, uses half the available parallelism, at least one. Prepares/binds the
/// package before admission; a successful compute-stage probe executes that same unit through
/// a fresh CPU registry. `Ok(Some(run))` is a completed run. `Ok(None)` declines without executing
/// or printing a discovery receipt, so the caller must continue through its ordinary route.
///
/// If preparation fails, a separate host-form kernel probe decides ownership: true returns the
/// original preparation diagnostics, while false or a probe error yields `Ok(None)`. Unlike the
/// automatic GPU route, this does not retry preparation. Paths, statistics retention, host effects,
/// successful exit handling, and panic propagation follow [`run_package_on_device_session_shaped`].
///
/// # Errors
/// Returns claimed preparation, admission, image/module, timing, or runtime failures without
/// reference fallback. Recorded runtime errors retain partial measurements.
pub fn run_package_on_cpu_device_session<H: radix_mir_values::Host + ?Sized>(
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
    let prepared = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        config,
        input,
        host,
        &faber_mir_seams(),
        |lowered, validated, exit_code, host, preparation_timing| {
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
                preparation_timing,
                config.stream_chunk_bytes,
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

/// Worker and partition request passed to device admission.
///
/// CPU partitions share the total worker budget; GPU routes retain the partition count but should
/// leave `workers` unset. Counts are nonzero by construction. The default is no worker override
/// and one partition; this carrier does not register runtimes or prove spanning support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuDeviceShape {
    /// Total CPU workers across partitions; `None` leaves route/runtime defaults in force.
    /// CPU session helpers resolve absence to half the available parallelism, at least one.
    pub workers: Option<std::num::NonZeroU32>,
    /// Requested logical partition count; CPU partitions share workers, whereas GPU memory
    /// sharing depends on the registered spanning runtime. One requests no spanning.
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

/// Return half the available parallelism as a nonzero worker count, clamped to `u32`.
/// A failed OS query falls back to one; this implementation always returns `Some`.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub(crate) fn default_cpu_workers() -> Option<std::num::NonZeroU32> {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    std::num::NonZeroU32::new(u32::try_from(cores / 2).unwrap_or(u32::MAX).max(1))
}

/// Construct the system GPU registry with unspanned Metal and one-partition CUDA policy.
///
/// Delegates to [`system_device_registry_spanning`]; no CPU runtime is registered. Metal discovery
/// and opening can occur immediately on macOS. CUDA registration probes driver-library presence,
/// deferring device discovery until admission. An empty registry is valid, not an error result:
/// later explicit selection distinguishes an unavailable class from no healthy admitted device.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub fn system_device_registry() -> radix_device_core::registry::DeviceRegistry {
    system_device_registry_spanning(MetalSpan::Unspanned, 1)
}

/// Memory/queue model to install when registering the first available Metal device.
///
/// This selects a runtime wrapper, not a partition count or an admission result. It has no Metal
/// effect on non-macOS hosts; CPU and CUDA registration are independent.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalSpan {
    /// One ordinary Metal runtime without a spanning wrapper.
    Unspanned,
    /// One allocation owner and queue shared by all logical partitions.
    Shared,
    /// Separate stores and queues for transport tests on one physical GPU.
    PrivateCopies,
}

/// Register available system GPU runtimes with the requested spanning policies.
///
/// AMD is always registered, as a single device (spanning several AMD GPUs is not built); a
/// host without the HIP runtime library fails its discovery with that reason.
///
/// CUDA is registered only when the driver library is present. `cuda_partitions > 1` requests a
/// physical-device spanning wrapper; otherwise the plain runtime is installed. Wrapper-construction
/// failure also installs the plain runtime, which refuses a later multi-partition request. This
/// parameter selects the wrapper, not the count later requested at admission: callers must pass a
/// matching shape when opening. Physical spanning uses the lowest healthy device ordinals with
/// separate memory and fails closed at open if too few devices exist.
///
/// On macOS, attempts to open only the first discovered Metal device. `metal_span` chooses a plain,
/// shared-owner, or private-copy runtime on that same device; it does not select multiple GPUs.
/// Metal discovery/open/wrapper failures silently omit that runtime. No CPU class is installed.
/// This helper returns no diagnostics and builds no package image; an empty result is valid.
/// Driver probing/opening can touch system libraries and hardware before later session admission.
#[cfg(all(feature = "run", feature = "device-runtime"))]
pub fn system_device_registry_spanning(
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables))] metal_span: MetalSpan,
    cuda_partitions: u32,
) -> radix_device_core::registry::DeviceRegistry {
    let mut registry = radix_device_core::registry::DeviceRegistry::new();
    if radix_device_cuda::driver_library_present() {
        registry.register(radix_device_cuda::system_runtime_for_partitions(
            cuda_partitions,
        ));
    }
    // AMD registers after CUDA: automatic selection takes the first healthy class in backend
    // order (Metal, CUDA, AMD), so AMD never displaces an existing choice. Unlike CUDA it is
    // registered even without the HIP runtime library: discovery then fails closed with the
    // runtime's own reason, so an explicit `--device amd` says the library is missing rather
    // than only that no runtime exists. Automatic selection skips a failed discovery.
    registry.register(Box::new(radix_device_amd::system_runtime()));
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
