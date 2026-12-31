//! Device-session MIR seams, FMIR device-section assembly, and per-session kernel dispatcher builder.
#![allow(dead_code)]

use std::path::Path;

pub use crate::package::mir::{faber_mir_seams, lowered_declares_kernels, mir_issue_diag};
use radix::module::diagnostics::Diagnostic;
use radix::program::mir::{DeviceSelection, mir_diag};

pub use crate::package::mir::{
    with_check_lowered_package_mir, with_interpreted_lowered_package_mir,
    with_linked_test_package_lowered_mir, with_linked_test_package_mir, with_lowered_package_mir,
};
pub use faber_device_runtime::registry_source::{LazySystemRegistry, RegistrySource};
pub use faber_device_runtime::session::elapsed_nanoseconds;

/// Construct `MirSeams` with the full device-section builder wired for FMIR payloads.
pub fn device_mir_seams() -> radix::program::mir::MirSeams {
    let mut seams = faber_mir_seams();
    seams.device_section_builder = device_section_builder;
    seams
}

/// Convert a public `faber_cli` CPU device shape to the device-runtime shape.
pub fn to_runtime_cpu_shape(shape: crate::package::mir::CpuDeviceShape) -> CpuDeviceShape {
    CpuDeviceShape {
        workers: shape.workers,
        partitions: shape.partitions,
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
        faber_device_runtime::device::device_program_with_emissions(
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
            faber_device_runtime::device::attach_dependency_cycle_locations(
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
    let refused = faber_device_runtime::device::metal_refused_kernels(lowered);
    if let Some((id, reason)) = refused
        .iter()
        .find(|(id, _)| program.kernels.iter().any(|kernel| kernel.function == *id))
    {
        let located = lowered
            .device_function_metadata
            .get(id)
            .and_then(|row| row.width_refusal)
            .and_then(|refusal| {
                faber_device_runtime::device::width_refusal_location(diagnostic_path, refusal)
            })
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
                faber_device_runtime::device::TARGET_REQUIREMENTS_ISSUE,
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
    let selection = prepared.device_selection.unwrap_or(DeviceSelection::Cpu);
    // Each kernel's emitted body, by entry: KIR lowering reads them.
    #[cfg(feature = "device")]
    let emissions: std::collections::BTreeMap<String, radix_kir_lower::KernelEmission> = program
        .kernels
        .iter()
        .map(|kernel| kernel.entry.clone())
        .zip(emissions)
        .collect();
    #[cfg(not(feature = "device"))]
    drop(emissions);
    #[allow(
        unused_mut,
        reason = "only a build with KIR printers fills the KIR records"
    )]
    let mut section = faber_device_runtime::device::device_section_for_program(
        &program,
        &semantics,
        &faber_device_runtime::device::DeviceSectionBuild {
            selection,
            inputs: &device_inputs,
        },
    )?;
    // The class records of the kernels whose launch KIR owns, for every
    // target a printer is built for (launch ownership).
    #[cfg(feature = "device")]
    {
        section.device_program.kir = faber_device_runtime::device::row_wire_records(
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
            faber_device_runtime::device::attention_wire_records(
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
pub use faber_device_runtime::receipt::{
    DeviceGpuTiming, DeviceRunReceipt, KirEmitterMetrics, KirLaunch, KirNotYet,
    KirSessionPrepareReceipt, OldPathLaunch, SpanAvoidable, StreamFallbackReceipt, StreamReceipt,
};
pub use faber_device_runtime::receipt::{
    distinct_launched_entry_count, kir_launches, kir_not_yet, old_path,
};

/// Measurements and discovery text retained after an in-process device run.
///
/// A successful route returns this directly; a recorded runtime failure can carry it inside
/// [`DeviceSessionFailure`]. It is not itself a success token or the entry's exit status.
/// At construction, `device` snapshots `phases`; later public-field mutation need not preserve
/// that agreement.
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
#[derive(Debug)]
pub struct DeviceSessionFailure {
    /// Preparation/admission diagnostics or the runner's recorded runtime failures.
    pub diagnostics: Vec<Diagnostic>,
    /// Partial outcome for a recorded execution failure; `None` for setup failure or conversion
    /// directly from diagnostics. It does not indicate whether admission printed a receipt.
    pub run: Option<DeviceSessionRun>,
}

impl From<Vec<Diagnostic>> for DeviceSessionFailure {
    fn from(diagnostics: Vec<Diagnostic>) -> Self {
        Self {
            diagnostics,
            run: None,
        }
    }
}

pub use faber_device_runtime::session::admit_device_session;
pub use faber_device_runtime::session::{
    AdmittedDeviceSession, identity_kernel_claims, open_device_session,
};

/// Detailed host wall clocks and optional trace for an admitted device run.
///
/// Durations are nanoseconds, not GPU time. Admission/preparation clocks and the dispatcher
/// snapshot remain private; `DeviceSessionRun::device` exposes their summary. The snapshot is
/// captured before the dispatcher's last owner drops, including after a recorded runtime failure.
/// Backend emission/PTX clocks subdivide image building but need not sum to its full wall time.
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
    /// Disjoint KIR session-preparation timings and process/program counts;
    /// `None` when no KIR session preparation ran.
    pub kir_prepare: Option<KirSessionPrepareReceipt>,
    /// Dispatcher setup and session-module compilation wall time, in nanoseconds, including
    /// the resource-layout preparation immediately before construction.
    pub module_compile_ns: u64,
    /// Wall time spent executing the entry, in nanoseconds.
    pub execution_ns: u64,
    /// Runtime/transfer/audit snapshot retained after the live dispatcher is dropped.
    dispatcher: faber_device_runtime::device::DispatcherReceipt,
    /// Captured kernel calls for a traced run; `None` means tracing was disabled, whereas an
    /// empty trace means tracing recorded no calls. Capture can itself download tensor data.
    pub kernel_trace: Option<radix_mir_values::kernel_trace::KernelTrace>,
    /// Program-local function ID, source name and observed entries, in ID order; includes zero.
    pub step_counts: Vec<(u32, String, u64)>,
}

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
        let kir_launches = kir_launches(&self.dispatcher);
        let old_path = old_path(&self.dispatcher);
        let kir_prepare = self
            .kir_prepare
            .clone()
            .map(|prep| prep.with_launched_entries(&kir_launches, &old_path));
        DeviceRunReceipt {
            step_counts: self.step_counts.clone(),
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
            kir_launches,
            kir_not_yet: kir_not_yet(&self.dispatcher),
            kir_stage_launches: self.dispatcher.kir_stage_launches,
            old_path,
            stream: self.dispatcher.stream.clone(),
            kir_prepare,
        }
    }
}

pub(crate) use faber_device_runtime::session::add_stage_sources;

/// Shared live dispatcher plus setup clocks for exactly one coherent lowered unit.
///
/// The runner's residency hook shares this ownership; image-build and module-compile clocks are
/// kept outside execution time. Dropping all owners releases this session's resources.
#[doc(hidden)]
pub struct SessionDispatcher {
    pub dispatcher:
        std::rc::Rc<std::cell::RefCell<faber_device_runtime::device::SessionKernelDispatcher>>,
    pub(crate) step_ids: Vec<radix_mir::MirFunctionId>,
    pub(crate) image_build_ns: u64,
    pub(crate) image_timing: faber_device_runtime::device::DeviceImageTiming,
    pub image_entry_sources: std::collections::BTreeMap<String, String>,
    pub(crate) image_kernel_count: u64,
    pub(crate) metal_library_compile_ns: u64,
    pub(crate) metal_pipeline_compile_ns: u64,
    pub(crate) kir_prepare: Option<KirSessionPrepareReceipt>,
    pub(crate) module_compile_ns: u64,
    pub capability_provider: Option<faber_leaf_core::machine_capability::CapabilityProvider>,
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
#[doc(hidden)]
pub fn session_dispatcher(
    input: &Path,
    admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
) -> Result<SessionDispatcher, Vec<Diagnostic>> {
    session_dispatcher_for_entries(input, admitted, lowered, validated, None)
}

/// Build the dispatcher with explicit admission roots, or use the program entry when absent.
pub fn session_dispatcher_for_entries(
    input: &Path,
    admitted: AdmittedDeviceSession,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    validated: &radix::module::mir::ValidatedMir<'_>,
    entries: Option<&[radix_mir::MirFunctionId]>,
) -> Result<SessionDispatcher, Vec<Diagnostic>> {
    use faber_device_runtime::device::{SessionKernelDispatcher, device_image_for_lowered_in};
    use faber_device_runtime::host_factory::host_error_diagnostic;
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
        capability_provider,
        ..
    } = admitted;
    let stream_enabled = stream_chunk_bytes.is_some();
    // A streamed launch cuts one lane range into chunks, so its class must state
    // the lane window even when the session has a single partition. The plain
    // image lowers lane grids without that window, which leaves the call on the
    // ordinary path with `lane_range_absent`.
    let backend = match backend {
        faber_device_runtime::device::DeviceImageBackend::Metal if stream_enabled => {
            faber_device_runtime::device::DeviceImageBackend::MetalSpanned
        }
        faber_device_runtime::device::DeviceImageBackend::Cuda if stream_enabled => {
            faber_device_runtime::device::DeviceImageBackend::CudaSpanned
        }
        backend => backend,
    };
    let image_start = Instant::now();
    let cuda = matches!(
        backend,
        faber_device_runtime::device::DeviceImageBackend::Cuda
            | faber_device_runtime::device::DeviceImageBackend::CudaSpanned
    );
    let amd = backend == faber_device_runtime::device::DeviceImageBackend::Amd;
    // Pointer-backed CUDA and AMD entries use the arena; CUDA KIR entries
    // override this before resource binding because their printed ABI is inline.
    let pointer_abi = cuda || amd;
    let gpu_library = if cuda {
        crate::package::resolve_cuda_libdevice(input).map_err(|diagnostic| vec![*diagnostic])?
    } else if amd {
        crate::package::resolve_amd_device_libs(input).map_err(|diagnostic| vec![*diagnostic])?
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
    let (mut image, omitted, image_timing, step_ids) = device_image_for_lowered_in(
        lowered,
        backend,
        gpu_library.as_deref(),
        determinism,
        entries,
    )
    .map_err(|mut diagnostics| {
        faber_device_runtime::device::attach_dependency_cycle_locations(&mut diagnostics, input);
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
                    .and_then(|refusal| {
                        faber_device_runtime::device::width_refusal_location(input, refusal)
                    });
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
            && omitted.iter().any(|(_, reason)| {
                reason.contains(faber_device_runtime::device::TARGET_REQUIREMENTS_ISSUE)
            });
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
        faber_device_runtime::device::DeviceImageBackend::CudaSpanned => {
            Some(radix_kir::Target::nvptx_sm80())
        }
        faber_device_runtime::device::DeviceImageBackend::MetalSpanned => {
            Some(radix_kir::Target::metal())
        }
        _ => None,
    };
    let placement = placement_target.map(|target| {
        // The launch is KIR's: each kernel's span is the one its class programs state.
        faber_device_runtime::device::placement_plan(
            lowered,
            &image,
            faber_device_runtime::device::SlabRole::launchable,
            Some(&target),
            faber_device_runtime::device::PlacementLimits {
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
    let mut kir_prepare: Option<KirSessionPrepareReceipt> = None;
    #[cfg(all(feature = "device", feature = "mir-clif"))]
    let mut cpu_kir_units: Option<faber_device_runtime::device::KirRowUnits> = None;
    if let Some(cpu) = &image.cpu {
        // The CPU device launches only through KIR: every kernel the recipes take is printed for
        // the Cranelift target and compiled into the image here, so the refusal checks below see
        // it served. A kernel no recipe takes is refused by name (`refused_kernels`).
        #[cfg(all(feature = "device", feature = "mir-clif"))]
        {
            let prep_start = Instant::now();
            let units: Vec<radix_kir_lower::KernelUnit> =
                image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let cpu_image_kernel_count = u64::try_from(units.len()).unwrap_or(u64::MAX);
            let mut sink = faber_device_runtime::device::ModuleSink::cpu(cpu.artifact());
            let units_start = Instant::now();
            let mut kir_units = faber_device_runtime::device::kir_session_units(
                faber_device_runtime::device::KirProgram {
                    units: &units,
                    emissions: &image.emissions,
                    functions: &validated.program().functions,
                    validation: lowered.validated.validation(),
                    metadata: &lowered.device_function_metadata,
                },
                faber_device_runtime::device::KirSelection {
                    providers_none,
                    determinism: if deterministic_kernels {
                        radix_kir::Determinism::Deterministic
                    } else {
                        radix_kir::Determinism::Bounded
                    },
                    device: device.clone(),
                    // Spanned lane grids emit `Window` and `SlabOrigin` slots so
                    // single-partition CPU streaming can execute chunked windows.
                    spanned: stream_enabled && partition_count == 1,
                    gpu_library: None,
                },
                &mut sink,
            )
            .map_err(|message| vec![mir_diag(input, message)])?;
            let units_wall_ns = elapsed_nanoseconds(units_start.elapsed())
                .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
            let units_emitter = sink.metrics().clone();
            let prepared_class_programs = kir_units.prepared_class_programs();
            let finish_start = Instant::now();
            let (modules, table, total_emitter) = sink
                .finish_cpu_with_metrics(&kir_units.units, &kir_units.gather_sites)
                .map_err(|message| vec![mir_diag(input, message)])?;
            let finish_wall_ns = elapsed_nanoseconds(finish_start.elapsed())
                .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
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
            let total_wall_ns = elapsed_nanoseconds(prep_start.elapsed())
                .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
            kir_prepare = Some(KirSessionPrepareReceipt::from_measurements(
                cpu_image_kernel_count,
                prepared_class_programs,
                total_wall_ns,
                units_wall_ns,
                &units_emitter,
                finish_wall_ns,
                &total_emitter,
            ));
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
        faber_device_runtime::device::CpuLaneEngine::shared().install(cpu);
    }
    let extents = image.extents;
    let empty_reductions = image.empty_reductions;
    let result_layouts = image.result_layouts;
    let virtual_point_results = image.virtual_point_results;
    let genus_layouts = image.genus_layouts;
    let resource_sources = image.resource_sources;
    let semantics = image.semantics;
    let prepared_regions = image.prepared_regions;
    let caller_regions = image.caller_regions;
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
    let group_full_writes = std::mem::take(&mut image.group_full_writes);
    let read_maps = std::mem::take(&mut image.read_maps);
    let identity_sums = std::mem::take(&mut image.identity_sums);
    let emissions = std::mem::take(&mut image.emissions);
    let kir_owned = std::mem::take(&mut image.kir_owned);
    let units: Vec<radix_kir_lower::KernelUnit> =
        image.kernels.into_iter().map(|(_, unit)| unit).collect();
    // Row kernels whose launch KIR owns: printed for the opened device's
    // target, one module per class (launch ownership, design unit 5). A row
    // kernel KIR cannot launch is refused by name; the session still opens.
    #[cfg(feature = "device")]
    let kir_units = if matches!(
        backend,
        faber_device_runtime::device::DeviceImageBackend::Metal
            | faber_device_runtime::device::DeviceImageBackend::MetalSpanned
            | faber_device_runtime::device::DeviceImageBackend::Cuda
            | faber_device_runtime::device::DeviceImageBackend::CudaSpanned
            | faber_device_runtime::device::DeviceImageBackend::Amd
    ) {
        // Every KIR kernel of the session (rows, GEMVs, scans, lanes) prints into
        // one sink: all Metal kernels are one library.
        let prep_start = Instant::now();
        let gpu_image_kernel_count = u64::try_from(units.len()).unwrap_or(u64::MAX);
        let mut sink = faber_device_runtime::device::ModuleSink::default();
        let units_start = Instant::now();
        let mut kir_units = faber_device_runtime::device::kir_session_units(
            faber_device_runtime::device::KirProgram {
                units: &units,
                emissions: &emissions,
                functions: &validated.program().functions,
                validation: validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            faber_device_runtime::device::KirSelection {
                providers_none,
                determinism,
                device,
                // User lane kernels launch through KIR on Metal and CUDA
                // (design unit 9b); a spanned image lowers each lane grid with
                // the partition's lane window as a stated launch parameter.
                spanned: matches!(
                    backend,
                    faber_device_runtime::device::DeviceImageBackend::MetalSpanned
                        | faber_device_runtime::device::DeviceImageBackend::CudaSpanned
                ),
                gpu_library: gpu_library.as_deref(),
            },
            &mut sink,
        )
        .map_err(|message| vec![mir_diag(input, message)])?;
        let units_wall_ns = elapsed_nanoseconds(units_start.elapsed())
            .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
        let units_emitter = sink.metrics().clone();
        // A kernel the image left to KIR (no body in the artifact) that this
        // device does not launch through KIR is refused by name: there is no
        // older body to run. A CUDA image and the spanned Metal image own every kernel, and the
        // session refuses each one KIR printed no class program for, with the reason its
        // old-path row carries.
        if !matches!(
            backend,
            faber_device_runtime::device::DeviceImageBackend::Cuda
                | faber_device_runtime::device::DeviceImageBackend::CudaSpanned
                | faber_device_runtime::device::DeviceImageBackend::Amd
                | faber_device_runtime::device::DeviceImageBackend::MetalSpanned
        ) {
            faber_device_runtime::device::refuse_unlaunched_kir_owned(
                &mut kir_units,
                &units,
                &kir_owned,
            );
        }
        let prepared_class_programs = kir_units.prepared_class_programs();
        let finish_start = Instant::now();
        let (modules, isolated, total_emitter) = sink
            .finish_with_metrics()
            .map_err(|message| vec![mir_diag(input, message)])?;
        let finish_wall_ns = elapsed_nanoseconds(finish_start.elapsed())
            .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
        kir_units.modules = modules;
        kir_units.isolated = isolated;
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
        let total_wall_ns = elapsed_nanoseconds(prep_start.elapsed())
            .ok_or_else(|| vec![mir_diag(input, "elapsed duration exceeds u64 nanoseconds")])?;
        kir_prepare = Some(KirSessionPrepareReceipt::from_measurements(
            gpu_image_kernel_count,
            prepared_class_programs,
            total_wall_ns,
            units_wall_ns,
            &units_emitter,
            finish_wall_ns,
            &total_emitter,
        ));
        Some(kir_units)
    } else {
        None
    };
    #[cfg(not(feature = "device"))]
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
    dispatcher
        .borrow_mut()
        .set_virtual_point_results(virtual_point_results);
    dispatcher.borrow_mut().set_return_shapes(return_shapes);
    dispatcher.borrow_mut().set_write_maps(write_maps);
    dispatcher
        .borrow_mut()
        .set_group_full_writes(group_full_writes);
    dispatcher
        .borrow_mut()
        .set_partition_facts(read_maps, identity_sums);
    #[cfg(feature = "device")]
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
        faber_device_runtime::device::DeviceImageBackend::Metal
            | faber_device_runtime::device::DeviceImageBackend::MetalSpanned
            | faber_device_runtime::device::DeviceImageBackend::Cuda
            | faber_device_runtime::device::DeviceImageBackend::CudaSpanned
            | faber_device_runtime::device::DeviceImageBackend::Amd
            | faber_device_runtime::device::DeviceImageBackend::Cpu
    ) {
        let refused = dispatcher.borrow().refused_kernels().clone();
        let diagnostics =
            kir_only_kernel_refusals(input, lowered, validated, interner, &refused, entries);
        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }
    }
    if matches!(
        backend,
        faber_device_runtime::device::DeviceImageBackend::MetalSpanned
            | faber_device_runtime::device::DeviceImageBackend::CudaSpanned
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
    faber_device_runtime::device::install_fault_sites(&fault_sites, |entry, sites| {
        dispatcher.borrow_mut().set_fault_sites(entry, sites);
    });
    dispatcher
        .borrow_mut()
        .set_genus_layouts(genus_layouts, interner.clone());
    dispatcher
        .borrow_mut()
        .set_resource_sources(resource_sources);
    dispatcher
        .borrow_mut()
        .install_device_semantics(semantics, prepared_regions, caller_regions);
    Ok(SessionDispatcher {
        dispatcher,
        step_ids,
        image_build_ns,
        image_timing,
        image_entry_sources,
        image_kernel_count,
        metal_library_compile_ns,
        metal_pipeline_compile_ns,
        kir_prepare,
        module_compile_ns,
        capability_provider,
    })
}

use faber_device_runtime::session::kir_only_kernel_refusals;

/// Internal execution failure retaining measurements only after a recorded runtime error.
///
/// Converting setup diagnostics uses `partial == None`; a returned runner outcome with errors
/// retains its clocks and optional requested meter. Host panics/exits bypass this carrier.
pub struct DeviceRunFailure {
    /// Setup diagnostics or converted runtime errors, ready for product reporting.
    pub(crate) diagnostics: Vec<Diagnostic>,
    /// Retained execution snapshot; the inner `None` means host statistics were not requested.
    partial: Option<(Option<radix_mir_values::RunnerStats>, DeviceRunPhases)>,
}

mod device_run_impls {
    use super::{
        DeviceRunFailure, DeviceRunPhases, DeviceSessionFailure, DeviceSessionRun, Diagnostic,
    };

    impl From<Vec<Diagnostic>> for DeviceRunFailure {
        fn from(diagnostics: Vec<Diagnostic>) -> Self {
            Self {
                diagnostics,
                partial: None,
            }
        }
    }

    impl DeviceRunFailure {
        /// Attach the already-reported discovery text only when a partial run snapshot exists.
        pub(super) fn into_session_failure(self, receipt: String) -> DeviceSessionFailure {
            DeviceSessionFailure {
                diagnostics: self.diagnostics,
                run: self
                    .partial
                    .map(|(stats, phases)| DeviceSessionRun::new(receipt, stats, phases)),
            }
        }
    }

    impl DeviceSessionRun {
        /// Snapshot the public receipt while retaining the more detailed phase clocks and trace.
        pub(super) fn new(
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
}

/// Probe whether host-form package MIR contains a compute-stage function.
///
pub use faber_device_runtime::system_registry::CpuDeviceShape;
pub use faber_device_runtime::system_registry::default_cpu_workers;
pub use faber_device_runtime::system_registry::{
    MetalSpan, cpu_device_registry, system_device_registry, system_device_registry_spanning,
};

#[cfg(test)]
#[path = "device_admission_test.rs"]
mod device_admission_tests;
