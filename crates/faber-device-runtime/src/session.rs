//! Admitted device sessions, reachability filtering, and KIR-only admission refusal builders.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

use radix_diagnostics::{Diagnostic, DiagnosticId};
use radix_types::DeviceSelection;

/// Construct a file-scoped package error for MIR/device callers.
#[must_use]
pub fn mir_diag(path: &Path, message: impl Into<String>) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(DiagnosticId::PackageBuildFailed, message)
        .with_file(path.display().to_string())
}

pub use crate::radix_device_core::registry::DeviceRegistry;

use crate::device::DeviceImageBackend;
use crate::host_factory::{discovery_receipt, host_error_diagnostic, open_device_selection};
use crate::system_registry::CpuDeviceShape;

/// Convert a wall-clock interval to receipt units; `None` refuses overflow rather than wrapping.
pub fn elapsed_nanoseconds(duration: Duration) -> Option<u64> {
    u64::try_from(duration.as_nanos()).ok()
}

/// Construct a package-MIR diagnostic at `path` with a stable named `issue` argument.
pub fn mir_issue_diag(path: &Path, issue: &'static str, message: impl Into<String>) -> Diagnostic {
    mir_diag(path, message).with_arg("issue", issue)
}

/// Add identity claims only for ordinary image units not already represented by an inferred entry.
pub fn identity_kernel_claims(
    program: &radix_mir::MirProgram,
    kernel_ids: impl IntoIterator<Item = radix_mir::MirFunctionId>,
    inferred: &[(radix_mir::MirFunctionId, radix_mir::MirFunctionId)],
) -> Vec<(radix_mir::MirFunctionId, radix_mir::MirFunctionId)> {
    let mut ids = BTreeSet::new();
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
pub struct AdmittedDeviceSession {
    /// Owned runtime session; dropped when the dispatcher's ownership is released.
    pub session: radix_device_core::session::DeviceSession,
    /// Backend selected from admitted class and partition count, not the original request.
    pub backend: DeviceImageBackend,
    /// Formatted discovery line without a newline; printing is controlled by the admission route.
    pub receipt: String,
    /// Time spent opening and admitting the session, in nanoseconds.
    pub admit_ns: u64,
    /// Whether to capture kernel calls instead of applying successful entry exit handling.
    pub trace_kernels: bool,
    /// The opened device's class and capabilities, which select the KIR
    /// target its kernels are printed for.
    pub device: (
        radix_device_core::backend::DeviceClass,
        radix_device_core::discovery::DeviceCapabilities,
    ),
    /// The smallest partition budget of the opened device, in bytes; zero when the device
    /// reports none. The placement policy reads this instead of live session statistics.
    pub min_budget_bytes: u64,
    /// The number of partitions the opened device spans (at least one).
    pub partition_count: usize,
    /// Whether the program's kernels are deterministic (`--deterministic`
    /// or `[device] deterministic = true`): bit-reproducible on this target.
    /// Off, they are checked within the tolerance bound.
    pub deterministic_kernels: bool,
    pub providers_none: bool,
    /// Configured stream backing limit; `None` keeps streaming admission off.
    pub stream_chunk_bytes: Option<std::num::NonZeroU64>,
    /// Point-in-time capability provider captured from the opened session without re-probing.
    pub capability_provider: Option<faber_leaf::machine_capability::CapabilityProvider>,
}

impl AdmittedDeviceSession {
    /// Test-only: choose the budget the package-derived placement plan reads, letting a
    /// package test hold the allocator roomy while the policy sees a tight limit.
    pub fn with_placement_budget(mut self, bytes: u64) -> Self {
        self.min_budget_bytes = bytes;
        self
    }

    /// Ask the driver to time every launch on the GPU, as the interpreted device route does when
    /// run statistics were requested. Takes effect for launches encoded after the call; a driver
    /// without timestamp support ignores it.
    pub fn arm_gpu_timing(&mut self, enabled: bool) {
        self.session.set_gpu_timing(enabled);
    }

    /// Open a validated cluster topology (GPU or CPU) into an `AdmittedDeviceSession` without
    /// printing its discovery receipt.
    pub fn open_cluster(
        input: &Path,
        config: crate::cluster::client::ClusterConfig,
    ) -> Result<Self, Vec<Diagnostic>> {
        let admit_start = Instant::now();
        let (opened, receipt) = crate::cluster::open::open(config)
            .map_err(|error| vec![host_error_diagnostic(&error)])?;
        Self::admit_opened(input, opened, receipt, admit_start)
    }

    pub fn open_cluster_topology(
        input: &Path,
        topology: crate::cluster::ClusterTopology,
    ) -> Result<Self, Vec<Diagnostic>> {
        let admit_start = Instant::now();
        let (opened, receipt) = topology
            .open()
            .map_err(|error| vec![host_error_diagnostic(&error)])?;
        Self::admit_opened(input, opened, receipt, admit_start)
    }

    pub fn admit_opened(
        input: &Path,
        opened: radix_device_core::registry::OpenedDevice,
        receipt: String,
        admit_start: Instant,
    ) -> Result<Self, Vec<Diagnostic>> {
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
        let capability_sample = crate::capability_provider::from_opened(&opened);
        let capability_provider = Some(crate::capability_provider::provider(move || {
            capability_sample.clone()
        }));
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
            capability_provider,
        })
    }
}

/// Open the selected device and print its discovery receipt before package preparation.
pub fn admit_device_session(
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
pub fn open_device_session(
    input: &Path,
    selection: DeviceSelection,
    registry: &mut radix_device_core::registry::DeviceRegistry,
    cpu: CpuDeviceShape,
) -> Result<AdmittedDeviceSession, Vec<Diagnostic>> {
    use radix_device_core::policy::BudgetRequest;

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

/// Credit each printed KIR stage entry to the source of the unit that owns it.
pub fn add_stage_sources<'a, S>(
    sources: &mut BTreeMap<String, String>,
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

/// Follow host calls and the compiler-generated device entries they select.
#[cfg(feature = "mir-clif")]
pub fn reachable_device_functions<'b, 'a: 'b>(
    lowered: impl Into<radix_mir::device::MirDeviceUnitView<'b, 'a>>,
    entries: &[radix_mir::MirFunctionId],
) -> std::collections::HashSet<radix_mir::MirFunctionId> {
    let lowered = lowered.into();
    let program = lowered.validated.program();
    let mut reached: std::collections::HashSet<_> = entries.iter().copied().collect();
    loop {
        let before = reached.len();
        let roots: Vec<_> = reached.iter().copied().collect();
        reached.extend(radix_mir_clif::capability::device_reachable_from_entries(
            program, &roots,
        ));
        for (variant, row) in lowered.device_function_metadata {
            if row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry
                && reached.contains(&row.identity.parent)
            {
                reached.insert(*variant);
            }
        }
        for range in &lowered.validated.validation().carried_ranges {
            if reached.contains(&range.entry)
                && let Some(step) = &range.step
            {
                reached.insert(step.function);
            }
        }
        if reached.len() == before {
            return reached;
        }
    }
}

/// The admission refusal of every reachable kernel a Metal, CUDA, AMD or CPU session cannot launch.
pub fn kir_only_kernel_refusals<'b, 'a: 'b>(
    input: &Path,
    #[cfg_attr(not(feature = "mir-clif"), allow(unused_variables))] lowered: impl Into<
        radix_mir::device::MirDeviceUnitView<'b, 'a>,
    >,
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix_lexer::Interner,
    refused: &BTreeMap<radix_mir::MirFunctionId, String>,
    #[cfg_attr(not(feature = "mir-clif"), allow(unused_variables))] entries: Option<
        &[radix_mir::MirFunctionId],
    >,
) -> Vec<Diagnostic> {
    let lowered = lowered.into();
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
        let roots = entries
            .map(<[_]>::to_vec)
            .or_else(|| names.explicit_entry_function().map(|entry| vec![entry.id]));
        roots.map(|roots| {
            if entries.is_some() {
                reachable_device_functions(lowered, &roots)
            } else {
                let mut reached: std::collections::HashSet<_> =
                    radix_mir_clif::capability::reachable_from_entries_with_device(
                        validated.program(),
                        &roots,
                        None,
                    )
                    .into_iter()
                    .collect();
                for (variant, row) in lowered.device_function_metadata {
                    if row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry
                        && reached.contains(&row.identity.parent)
                    {
                        reached.insert(*variant);
                    }
                }
                reached
            }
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
