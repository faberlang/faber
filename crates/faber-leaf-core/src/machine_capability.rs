//! Neutral, point-in-time device capability carrier supplied by an embedding host.
use std::sync::{Arc, Mutex};

use crate::error::LeafError;
use crate::value::{Arg, Reply};

/// A device observed by a host provider. Unknown values remain `None`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityDevice {
    pub ordinal: u32,
    pub device_model: Option<String>,
    pub unified_memory: bool,
    pub api_total_bytes: u64,
    pub available_bytes: Option<u64>,
    /// None means healthy; otherwise the device is degraded for this reason.
    pub degraded: Option<String>,
    /// Host-resolved selection, not inferred from discovery.
    pub active: Option<bool>,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub sm_count: u32,
    pub max_threads_per_workgroup: u32,
    pub workgroup_shared_memory_min_bytes: u32,
    pub workgroup_shared_memory_max_bytes: u32,
    pub collective_width: u32,
    pub dtype_surface: Vec<String>,
    pub probe: String,
    pub tool_versions: String,
}

/// Per-backend discovery result, including explicit failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapabilityBackend {
    Devices(Vec<CapabilityDevice>),
    Unavailable(String),
}

/// Fixed backend rows prevent providers from accidentally omitting a class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityReport {
    pub cpu: CapabilityBackend,
    pub metal: CapabilityBackend,
    pub cuda: CapabilityBackend,
    pub amd: CapabilityBackend,
}

/// A provider is called outside the slot lock on every request, without caching.
pub type CapabilityProvider = Arc<dyn Fn() -> CapabilityReport + Send + Sync>;
static PROVIDER: Mutex<Option<CapabilityProvider>> = Mutex::new(None);

/// Install or replace the process-wide capability provider.
pub fn install_capability_provider(provider: CapabilityProvider) {
    *PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(provider);
}

/// RAII guard restoring the previous capability provider when dropped.
pub struct CapabilityProviderGuard {
    previous: Option<CapabilityProvider>,
}

impl Drop for CapabilityProviderGuard {
    fn drop(&mut self) {
        *PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = self.previous.take();
    }
}

/// Install or clear the process-wide capability provider for the lifetime of the returned guard.
///
/// The previous provider (if any) is restored unconditionally when the guard drops,
/// including during stack unwinding.
pub fn scope_capability_provider(provider: Option<CapabilityProvider>) -> CapabilityProviderGuard {
    let mut slot = PROVIDER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous = std::mem::replace(&mut *slot, provider);
    CapabilityProviderGuard { previous }
}

#[doc(hidden)]
pub fn reset() {
    *PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn map(fields: Vec<(&str, Reply)>) -> Reply {
    Reply::Map(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}
fn text(value: Option<String>) -> Reply {
    value.map_or(Reply::Nil, Reply::Str)
}
fn number(value: u64) -> Reply {
    Reply::Int(i64::try_from(value).unwrap_or(i64::MAX))
}
fn device(d: CapabilityDevice) -> Reply {
    map(vec![
        ("ordinal", number(d.ordinal.into())),
        ("device_model", text(d.device_model)),
        ("unified_memory", Reply::Bool(d.unified_memory)),
        (
            "memory",
            map(vec![
                ("api_total_bytes", number(d.api_total_bytes)),
                (
                    "available_bytes",
                    d.available_bytes.map_or(Reply::Nil, number),
                ),
            ]),
        ),
        (
            "health",
            Reply::Str(
                if d.degraded.is_some() {
                    "degraded"
                } else {
                    "healthy"
                }
                .into(),
            ),
        ),
        ("health_reason", text(d.degraded)),
        ("active", d.active.map_or(Reply::Nil, Reply::Bool)),
        ("compute_major", number(d.compute_major.into())),
        ("compute_minor", number(d.compute_minor.into())),
        ("sm_count", number(d.sm_count.into())),
        (
            "max_threads_per_workgroup",
            number(d.max_threads_per_workgroup.into()),
        ),
        (
            "workgroup_shared_memory_min_bytes",
            number(d.workgroup_shared_memory_min_bytes.into()),
        ),
        (
            "workgroup_shared_memory_max_bytes",
            number(d.workgroup_shared_memory_max_bytes.into()),
        ),
        ("collective_width", number(d.collective_width.into())),
        (
            "dtype_surface",
            Reply::List(d.dtype_surface.into_iter().map(Reply::Str).collect()),
        ),
        ("probe", Reply::Str(d.probe)),
        ("tool_versions", Reply::Str(d.tool_versions)),
    ])
}
fn backend(name: &str, value: CapabilityBackend) -> Reply {
    let (devices, reason) = match value {
        CapabilityBackend::Devices(devices) => (devices.into_iter().map(device).collect(), None),
        CapabilityBackend::Unavailable(reason) => (vec![], Some(reason)),
    };
    map(vec![
        ("name", Reply::Str(name.into())),
        ("devices", Reply::List(devices)),
        ("unavailable", text(reason)),
    ])
}

#[doc(hidden)]
pub fn serve(args: &[Arg]) -> Result<Reply, LeafError> {
    if !args.is_empty() {
        return Err(LeafError::invalid_argument(
            "machina:capability",
            "expected no arguments",
        ));
    }
    let provider = PROVIDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let report = provider.map_or_else(
        || {
            let missing =
                || CapabilityBackend::Unavailable("no capability provider installed".into());
            CapabilityReport {
                cpu: missing(),
                metal: missing(),
                cuda: missing(),
                amd: missing(),
            }
        },
        |provider| provider(),
    );
    Ok(map(vec![(
        "backends",
        Reply::List(vec![
            backend("cpu", report.cpu),
            backend("metal", report.metal),
            backend("cuda", report.cuda),
            backend("amd", report.amd),
        ]),
    )]))
}
