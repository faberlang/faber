//! Product policy at the boundary between device selection and runtime admission.
//!
//! Accepts an already-resolved `DeviceSelection`, a device-program requirement,
//! memory-budget request, CPU worker/partition shape, and an injected registry.
//! Without a device program, `auto`, `interpreter`, and `cpu` return no device;
//! explicit GPU selections are rejected. With one, admission delegates to the
//! registry: `auto` considers GPU backends, while explicit classes never fall back.
//! No runtime is registered by this module. `interpreter` means the CPU device class
//! on the admission path, not an unconditional bypass to ordinary host execution.
//!
//! Successful admission transfers a runtime and its discovery snapshot out of the
//! registry. Discovery and partition opening can touch hardware; failures become
//! structured diagnostics, not a retry through the MIR runner. The adapter requests
//! no kernel compilation or program-buffer allocation; runtime discovery and
//! partition opening remain effectful. Admission does not prove launches succeed.
//! Receipt construction only reads the snapshot and does not print. `package::mir`
//! owns system registry construction, session creation, receipt reporting, and
//! subsequent execution; `commands::run` owns CLI/manifest precedence in production.
//!
//! Device execution is not sandboxed by admission. The Metal, CUDA and AMD routes compile
//! and launch package-supplied device code in-process through system drivers; selecting
//! a device is not a memory-safety guarantee for untrusted package code.

use radix::module::diagnostics::Diagnostic;
use radix::program::mir::DeviceSelection;
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::error::HostError;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{
    DeviceRegistry, DeviceSelection as RegistrySelection, OpenedDevice,
};

use crate::system_registry::CpuDeviceShape;

/// Stable issue and `code` argument for an explicit GPU selection without a
/// device program. CPU/reference/automatic selections do not use this refusal.
pub const E_NO_DEVICE_PROGRAM: &str = "E_NO_DEVICE_PROGRAM";

/// Preserve a host failure's message and named facts in an error diagnostic.
///
/// The host code is copied into both `issue` and a named `code` argument; it is
/// not assigned to the diagnostic's top-level code field. Existing arguments are
/// appended unchanged, including duplicate names. The top-level code is `PKG001`,
/// matching product package diagnostics. This does not print, terminate, or choose
/// an alternative execution route.
#[must_use]
pub fn host_error_diagnostic(error: &HostError) -> Diagnostic {
    error.args.iter().fold(
        Diagnostic::from_id_bridged_with_message(
            radix::module::diagnostics::DiagnosticId::PackageBuildFailed,
            &error.message,
        )
        .with_arg("issue", error.code.clone())
        .with_arg("code", error.code.clone())
        .with_arg("detail", error.message.clone()),
        |diagnostic, (name, value)| diagnostic.with_arg(name, value.clone()),
    )
}

/// Translate compiler-facing selections to registry classes. `interpreter` and
/// `cpu` both request the CPU runtime when a device program requires admission.
const fn registry_selection(selection: DeviceSelection) -> RegistrySelection {
    match selection {
        DeviceSelection::Auto => RegistrySelection::Auto,
        DeviceSelection::Interpreter | DeviceSelection::Cpu => {
            RegistrySelection::Class(DeviceClass::Cpu)
        }
        DeviceSelection::Metal => {
            RegistrySelection::Class(DeviceClass::Backend(DeviceBackend::Metal))
        }
        DeviceSelection::Cuda => {
            RegistrySelection::Class(DeviceClass::Backend(DeviceBackend::Cuda))
        }
        DeviceSelection::Amd => RegistrySelection::Class(DeviceClass::Backend(DeviceBackend::Amd)),
    }
}

/// Refuse an explicit GPU before discovery when there is no device program.
fn no_device_program(selection: DeviceSelection) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::NoDeviceProgram,
        format!(
            "package has no device program; the explicitly selected device `{}` requires one",
            selection.spelling()
        ),
    )
    .with_arg("code", E_NO_DEVICE_PROGRAM.to_owned())
    .with_arg("selection", selection.spelling().to_owned())
}

/// Stable issue and `code` argument for `--device amd` with more than one partition.
pub const E_AMD_PARTITIONS: &str = "E_AMD_PARTITIONS";

/// Refuse a multi-partition AMD request by name: spanning a logical device across several
/// AMD GPUs is not built, and a silent single-partition run would misreport the request.
#[must_use]
pub fn amd_partitions_refusal(partitions: u32) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::AmdPartitionsUnsupported,
        format!(
            "`--device amd` does not support `--partitions {partitions}`: spanning one logical device across several AMD GPUs is not built; use one partition"
        ),
    )
    .with_arg("code", E_AMD_PARTITIONS.to_owned())
    .with_arg("selection", "amd".to_owned())
    .with_arg("partitions", partitions.to_string())
}

/// Admit a logical device, or explicitly select the non-device route.
///
/// The caller determines `requires_device` from its program/route and registers
/// available runtimes first. When it is false, `auto`, `interpreter`, and `cpu`
/// return `Ok(None)` without inspecting `request`, `cpu`, or the registry. Metal
/// and CUDA instead fail before discovery. `None` does not mean admission failed.
///
/// When it is true, `Ok(Some(opened))` owns the selected runtime, admitted
/// partitions, and discovery snapshot. The registry discovers candidates, resolves
/// `request` against device memory and admission policy, and opens partitions;
/// it does not compile or launch package kernels here. Worker counts require an
/// explicit CPU class; multiple partitions require an explicit class whose runtime
/// supports spanning. `interpreter` maps to the CPU class on this path. With no
/// explicit worker count, the CPU registry uses its discovery-reported count.
///
/// Automatic selection excludes CPU. Discovery failure or no healthy device can
/// make it try another registered GPU class; memory-budget refusal or partition
/// opening failure stops admission rather than trying another class. An explicit
/// class never changes to a different class, even when discovery fails.
///
/// A successful open removes that runtime from the registry. A runtime failure
/// during partition opening can also remove/drop it; callers must not assume an
/// error leaves the registry unchanged or permits retry without registration.
///
/// # Errors
/// Returns `E_NO_DEVICE_PROGRAM` for an explicit GPU without a device program.
/// Registry refusals preserve the host issue and arguments and add `selection`
/// and `requires_device`. These include `E_DEVICE_UNAVAILABLE` for an unregistered
/// explicit class, `E_DEVICE_NONE_ADMITTED` when no candidate survives discovery
/// and health checks (including failed discovery of an explicit class),
/// `E_DEVICE_BUDGET_EXCEEDED` for memory policy refusal, and `E_INVALID_ARGS` for
/// invalid worker/partition requests. Discovery failures contribute refusal facts
/// to the no-admitted error; partition-opening errors retain their own host facts.
/// No failure triggers CPU fallback.
pub fn open_device_selection(
    registry: &mut DeviceRegistry,
    selection: DeviceSelection,
    requires_device: bool,
    request: BudgetRequest,
    cpu: CpuDeviceShape,
) -> Result<Option<OpenedDevice>, Diagnostic> {
    if !requires_device {
        return match selection {
            DeviceSelection::Auto | DeviceSelection::Interpreter | DeviceSelection::Cpu => Ok(None),
            explicit => Err(no_device_program(explicit)),
        };
    }
    if selection == DeviceSelection::Amd && cpu.partitions.get() > 1 {
        return Err(amd_partitions_refusal(cpu.partitions.get()));
    }
    registry
        .open_partitioned(
            registry_selection(selection),
            request,
            cpu.workers,
            cpu.partitions,
        )
        .map(Some)
        .map_err(|error| {
            host_error_diagnostic(&error)
                .with_arg("selection", selection.spelling().to_owned())
                .with_arg("requires_device", requires_device.to_string())
        })
}

/// Owned summary of admission facts for a user-visible discovery line.
///
/// Construct with `discovery_receipt` to obtain a consistent snapshot-derived
/// name and budget. This is not live telemetry or proof of a successful launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceDiscoveryReceipt {
    /// Admitted class: CPU or a specific GPU backend, not the requested selection.
    pub class: DeviceClass,
    /// First partition's hardware model from discovery; class spelling if absent.
    /// An explicitly reported empty model string remains empty.
    pub device_name: String,
    /// Sum of partition budgets in bytes, saturating at `u64::MAX` on overflow.
    /// This is an admission allowance, not reported physical memory or the limit
    /// for a buffer that must be replicated in every partition.
    pub budget_bytes: u64,
    /// Number of admitted partitions; at least one when built by `discovery_receipt`.
    /// Multiple partitions can share one physical device or span physical devices;
    /// this count is neither a physical-device count nor a CPU worker count.
    pub partitions: usize,
    /// Each admitted partition's bound physical identity, in partition order.
    /// Empty for a one-partition admission, which the historical line already
    /// describes; a spanned admission keeps every partition's identity so a
    /// physical audit can require distinct devices rather than infer them.
    pub partition_identities: Vec<String>,
}

impl DeviceDiscoveryReceipt {
    /// Render one discovery line without a trailing newline or any output effect.
    ///
    /// Includes a partition suffix only when the count is greater than one.
    /// Fields are interpolated as supplied; manually constructed receipts are
    /// neither validated nor escaped.
    #[must_use]
    pub fn render(&self) -> String {
        let span = if self.partitions > 1 {
            format!(", {} partitions", self.partitions)
        } else {
            String::new()
        };
        let admitted = if self.partition_identities.is_empty() {
            String::new()
        } else {
            format!(" [admitted: {}]", self.partition_identities.join("; "))
        };
        format!(
            "device: selected backend `{}` on {} (memory budget {} bytes{span}){admitted}",
            self.class.spelling(),
            self.device_name,
            self.budget_bytes
        )
    }
}

/// Copy admission facts without rediscovery, I/O, or mutation of the open device.
///
/// The name is the model associated with the first partition's bound identity in
/// the admission snapshot. Missing binding, snapshot entry, or model falls back
/// to the class spelling. For a spanned device this is not a list of all models;
/// budget and count, however, cover every partition. The receipt owns its strings
/// and remains a record of admission even if the runtime or device changes later.
#[must_use]
pub fn discovery_receipt(opened: &OpenedDevice) -> DeviceDiscoveryReceipt {
    let class = opened.device.class();
    let device_name = opened
        .device
        .bound_device()
        .and_then(|identity| {
            opened
                .snapshot
                .devices()
                .values()
                .find(|entry| &entry.identity == identity)
        })
        .and_then(|entry| entry.device_model.clone())
        .unwrap_or_else(|| class.spelling().to_owned());
    let partitions = opened.partition_count();
    let partition_identities = if partitions > 1 {
        opened
            .partitions()
            .enumerate()
            .map(|(index, partition)| match partition.bound_device() {
                Some(identity) => format!("partition {index}: {identity}"),
                None => format!("partition {index}: unknown"),
            })
            .collect()
    } else {
        Vec::new()
    };
    DeviceDiscoveryReceipt {
        class,
        device_name,
        budget_bytes: opened.budget_bytes(),
        partitions,
        partition_identities,
    }
}

#[cfg(test)]
#[path = "host_factory_test.rs"]
mod tests;
