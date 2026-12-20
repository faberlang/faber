//! Caller-driven device demand tracking and conservative invalidation planning (G3, #347).
//!
//! Reverse dependencies run from callers back to providers: `crate::qualify::qualify_program`
//! can synthesize a `<name>__device` clone inside an unchanged helper module (or drop an obsolete
//! clone when the last device caller stops calling it) solely because a caller changed.
//!
//! This module tracks the single named eligibility class — caller-driven device demand for
//! dual-called helpers under the active device/numerical policy profile (`safe`, `deterministic`,
//! `helper_inference`, `DeviceMode`, `keeps_authored_form`, `keep_authored_constants`):
//!
//! - Captures per-module direct caller demand summaries using the exact same helper-demand scans
//!   as `crate::qualify::qualify_program_with_report` (zero drift with real qualification).
//! - Computes reverse-dependency demander sets (`provider_export -> callers`) and effective
//!   provider demand sets via a pure in-memory fixed-point over recorded summaries.
//! - Records selected device clone identities, applied cross-module call rewrites, `force_clone`
//!   seeds, and qualification refusals alongside the policy profile.
//! - Handles **addition** of a new device demand (invalidates affected provider), **sharing** of
//!   a helper across multiple device callers (removing one keeps the clone), and **removal** of
//!   the last device use (invalidates the unchanged provider to remove the obsolete clone).
//! - Fails closed to [`DeviceDemandReuseVerdict::FullFallback`] whenever recorded evidence cannot
//!   prove equivalence (missing baseline, digest/schema/package mismatch, policy switch,
//!   entryless package with unknown external callers, unresolved/untracked import demand, cycles,
//!   missing provider summaries, or qualification refusals).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use radix_module::driver::{Config, keeps_authored_form};
use serde::{Deserialize, Serialize};

use super::policy_fingerprint::TierLoweringPolicy;
use super::{
    LogicalModuleId, PackageInstanceId, Sha256Hex, hash_len_prefixed_str, normalize_source_path,
};
use crate::analyze::{AnalyzedProgram, ModuleId};
use crate::qualify::{
    QualificationDeviceReport, QualifiedCallRewrite, QualifiedCloneRecord, QualifiedRefusal,
    RawModuleCallerDemand, collect_module_caller_demand,
};

mod map_as_entries {
    use std::collections::BTreeMap;

    use serde::de::DeserializeOwned;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<K, V, S>(map: &BTreeMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        K: Serialize,
        V: Serialize,
        S: Serializer,
    {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, K, V, D>(deserializer: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Ord + DeserializeOwned,
        V: DeserializeOwned,
        D: Deserializer<'de>,
    {
        let entries: Vec<(K, V)> = Vec::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// Schema version of [`DeviceDemandSnapshot`] payloads.
pub const DEVICE_DEMAND_SCHEMA_VERSION: u32 = 1;

const DEVICE_DEMAND_POLICY_DOMAIN_V1: &[u8] = b"faber.ir-cache.device-demand-policy.v1\0";
const DEVICE_DEMAND_SNAPSHOT_DOMAIN_V1: &[u8] = b"faber.ir-cache.device-demand-snapshot.v1\0";

/// Device and numerical qualification policy profile bound to a [`DeviceDemandSnapshot`].
///
/// Any change to `safe`, `deterministic`, `helper_inference`, `device_mode`, `target_name`,
/// `keeps_authored_form`, or `keep_authored_constants` disables incremental reuse and forces
/// fresh qualification.
#[allow(clippy::struct_excessive_bools)] // WHY: each flag mirrors an independent qualification policy input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceDemandPolicyProfile {
    /// Kernel safe switch (`Config::deny_kernel_tiers` / `--safe`).
    pub safe: bool,
    /// Kernel determinism switch (`Config::deterministic_kernels` / `--deterministic`).
    pub deterministic: bool,
    /// Whether verified local ordinary helpers are inferred as device-eligible
    /// (`DeviceMode::infers_local_kernel_helpers()`).
    pub helper_inference: bool,
    /// Canonical `DeviceMode` spelling (`"explicit"` or `"eligible"`).
    pub device_mode: String,
    /// Canonical target spelling (`Target::as_str()`).
    pub target_name: String,
    /// Whether `target` preserves authored constant forms (`keeps_authored_form`).
    pub keeps_authored_form: bool,
    /// Whether authored constants are explicitly preserved (`Config::keep_authored_constants`).
    pub keep_authored_constants: bool,
}

impl DeviceDemandPolicyProfile {
    /// Construct the policy profile directly from a live driver [`Config`].
    #[must_use]
    pub fn from_config(config: &Config) -> Self {
        Self {
            safe: config.deny_kernel_tiers,
            deterministic: config.deterministic_kernels,
            helper_inference: config.device_mode.infers_local_kernel_helpers(),
            device_mode: config.device_mode.as_str().to_owned(),
            target_name: config.target.as_str().to_owned(),
            keeps_authored_form: keeps_authored_form(config.target),
            keep_authored_constants: config.keep_authored_constants,
        }
    }

    /// Construct the policy profile from an existing [`TierLoweringPolicy`] fingerprint section.
    #[must_use]
    pub fn from_tier_lowering_policy(
        policy: &TierLoweringPolicy,
        target_name: impl Into<String>,
        keeps_authored_form: bool,
        keep_authored_constants: bool,
    ) -> Self {
        let helper_inference = matches!(policy.device_mode.as_str(), "explicit" | "eligible");
        Self {
            safe: policy.deny_kernel_tiers,
            deterministic: policy.deterministic_kernels,
            helper_inference,
            device_mode: policy.device_mode.clone(),
            target_name: target_name.into(),
            keeps_authored_form,
            keep_authored_constants,
        }
    }

    /// Compute the domain-separated SHA-256 digest of this policy profile.
    #[must_use]
    pub fn digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(DEVICE_DEMAND_POLICY_DOMAIN_V1);
        hasher.update(&[
            u8::from(self.safe),
            u8::from(self.deterministic),
            u8::from(self.helper_inference),
            u8::from(self.keeps_authored_form),
            u8::from(self.keep_authored_constants),
        ]);
        hash_len_prefixed_str(&mut hasher, &self.device_mode);
        hash_len_prefixed_str(&mut hasher, &self.target_name);
        Sha256Hex::from_hasher(hasher)
    }

    /// Compare two policy profiles and return one [`DemandFallbackReason::PolicyChanged`] per
    /// differing field in deterministic order.
    #[must_use]
    pub fn diff_reasons(&self, current: &Self) -> Vec<DemandFallbackReason> {
        let mut reasons = Vec::new();
        if self.safe != current.safe {
            reasons.push(DemandFallbackReason::PolicyChanged {
                field: "safe".to_owned(),
                baseline: self.safe.to_string(),
                current: current.safe.to_string(),
            });
        }
        if self.deterministic != current.deterministic {
            reasons.push(DemandFallbackReason::PolicyChanged {
                field: "deterministic".to_owned(),
                baseline: self.deterministic.to_string(),
                current: current.deterministic.to_string(),
            });
        }
        if self.helper_inference != current.helper_inference {
            reasons.push(DemandFallbackReason::PolicyChanged {
                field: "helper_inference".to_owned(),
                baseline: self.helper_inference.to_string(),
                current: current.helper_inference.to_string(),
            });
        }
        if self.device_mode != current.device_mode {
            reasons.push(DemandFallbackReason::PolicyChanged {
                field: "device_mode".to_owned(),
                baseline: self.device_mode.clone(),
                current: current.device_mode.clone(),
            });
        }
        if self.target_name != current.target_name {
            reasons.push(DemandFallbackReason::PolicyChanged {
                field: "target_name".to_owned(),
                baseline: self.target_name.clone(),
                current: current.target_name.clone(),
            });
        }
        if self.keeps_authored_form != current.keeps_authored_form {
            reasons.push(DemandFallbackReason::PolicyChanged {
                field: "keeps_authored_form".to_owned(),
                baseline: self.keeps_authored_form.to_string(),
                current: current.keeps_authored_form.to_string(),
            });
        }
        if self.keep_authored_constants != current.keep_authored_constants {
            reasons.push(DemandFallbackReason::PolicyChanged {
                field: "keep_authored_constants".to_owned(),
                baseline: self.keep_authored_constants.to_string(),
                current: current.keep_authored_constants.to_string(),
            });
        }
        reasons
    }
}

/// Canonical `(provider_module, export_name)` coordinate targeted by a caller demand edge.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DemandTargetExport {
    /// Logical module owning the demanded export.
    pub provider: LogicalModuleId,
    /// Original exported function name on `provider`.
    pub export_name: String,
}

impl DemandTargetExport {
    /// Construct a canonical demand target coordinate.
    #[must_use]
    pub fn new(provider: LogicalModuleId, export_name: impl Into<String>) -> Self {
        Self {
            provider,
            export_name: export_name.into(),
        }
    }
}

/// Persisted per-module direct caller demand summary used for incremental fixed-point recompute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleDeviceDemandSummary {
    /// Canonical logical module identity.
    pub module: LogicalModuleId,
    /// Whether this module owns an entry block or test function.
    pub has_local_entry_or_test: bool,
    /// Sorted names of local explicit device roots (AIR-lane bodies and graphics stages).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub local_device_roots: BTreeSet<String>,
    /// Sorted names of local `kernel` functions.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub kernel_functions: BTreeSet<String>,
    /// Imported exports demanded directly by this module's own device roots.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub own_device_demands: BTreeSet<DemandTargetExport>,
    /// Imported exports demanded directly by this module's own host roots.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub own_host_demands: BTreeSet<DemandTargetExport>,
    /// Per-function device-context forwarding deltas: demanding `fn_name` in device context
    /// transitively demands these imported exports.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub device_forwarding: BTreeMap<String, BTreeSet<DemandTargetExport>>,
    /// Per-function host-context forwarding deltas: demanding `fn_name` in host context
    /// transitively demands these imported exports.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub host_forwarding: BTreeMap<String, BTreeSet<DemandTargetExport>>,
    /// Imported calls whose binding could not be resolved to a tracked local package module.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub unresolved_import_calls: BTreeSet<String>,
}

/// Recorded device clone identity synthesized inside a provider module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceCloneIdentity {
    /// Original host helper function name.
    pub orig_name: String,
    /// Synthesized device clone name (typically `<orig_name>__device`).
    pub clone_name: String,
    /// `true` when exposed on `file_interface.exports` for cross-module call retargeting.
    pub exported_for_importers: bool,
}

impl From<&QualifiedCloneRecord> for DeviceCloneIdentity {
    fn from(record: &QualifiedCloneRecord) -> Self {
        Self {
            orig_name: record.orig_name.clone(),
            clone_name: record.clone_name.clone(),
            exported_for_importers: record.exported_for_importers,
        }
    }
}

/// Recorded cross-module device call rewrite applied inside a caller module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceCallRewriteRecord {
    /// Import binding name or module path matched during retargeting.
    pub binding: String,
    /// Original exported function name on the provider.
    pub orig_export: String,
    /// Retargeted clone export name on the provider.
    pub clone_export: String,
}

impl From<&QualifiedCallRewrite> for DeviceCallRewriteRecord {
    fn from(record: &QualifiedCallRewrite) -> Self {
        Self {
            binding: record.binding.clone(),
            orig_export: record.orig_export.clone(),
            clone_export: record.clone_export.clone(),
        }
    }
}

/// Compact persisted record of one qualification refusal diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceRefusalRecord {
    /// Optional diagnostic code (for example `"SEM008"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Optional structured `reason` argument value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Optional file path attributed to the refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Diagnostic message text.
    pub message: String,
}

impl From<&QualifiedRefusal> for DeviceRefusalRecord {
    fn from(record: &QualifiedRefusal) -> Self {
        Self {
            code: record.code.clone(),
            reason: record.reason.clone(),
            file: record.file.clone(),
            message: record.message.clone(),
        }
    }
}

/// Typed reason requiring conservative fallback to fresh package qualification.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DemandFallbackReason {
    /// No baseline demand snapshot was supplied.
    MissingBaseline,
    /// Snapshot schema version did not match [`DEVICE_DEMAND_SCHEMA_VERSION`].
    SchemaVersionMismatch {
        /// Version found in the snapshot.
        found: u32,
        /// Expected version.
        expected: u32,
    },
    /// Snapshot content digest failed verification (tampered or corrupted evidence).
    SnapshotDigestMismatch,
    /// Baseline snapshot belonged to a different package instance.
    PackageInstanceMismatch {
        /// Expected package instance.
        expected: PackageInstanceId,
        /// Found package instance.
        found: PackageInstanceId,
    },
    /// A device or numerical qualification policy knob changed relative to baseline.
    PolicyChanged {
        /// Name of the changed policy field.
        field: String,
        /// Baseline field value.
        baseline: String,
        /// Current field value.
        current: String,
    },
    /// Package had no entry point or test root, so unknown external callers may exist.
    PackageHasNoEntryOrTest,
    /// A caller invoked an imported function that could not be resolved inside the local graph.
    UnresolvedImportDemand {
        /// Caller logical module containing the unresolved import call.
        caller: LogicalModuleId,
        /// Human-readable unresolved call description.
        call: String,
    },
    /// A demand edge targeted a provider module absent from the recorded summary set.
    MissingProviderModule {
        /// Caller module carrying the dangling edge.
        caller: LogicalModuleId,
        /// Missing provider module.
        provider: LogicalModuleId,
    },
    /// A caller module expected by the plan lacked a recorded demand summary.
    MissingCallerSummary {
        /// Module missing its summary.
        module: LogicalModuleId,
    },
    /// An untracked or external dependency forced conservative fallback.
    UntrackedDependency {
        /// Human-readable explanation of the untracked dependency.
        detail: String,
    },
    /// Qualification refused the baseline or current build.
    QualificationRefused {
        /// Number of refusal diagnostics observed.
        count: usize,
    },
    /// Evidence was explicitly marked incomplete or outside this eligibility class.
    UnsupportedEvidence {
        /// Human-readable reason evidence was rejected.
        detail: String,
    },
}

impl fmt::Display for DemandFallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBaseline => f.write_str("missing baseline device demand snapshot"),
            Self::SchemaVersionMismatch { found, expected } => write!(
                f,
                "device demand schema version mismatch (found {found}, expected {expected})"
            ),
            Self::SnapshotDigestMismatch => {
                f.write_str("device demand snapshot digest verification failed")
            }
            Self::PackageInstanceMismatch { expected, found } => write!(
                f,
                "package instance mismatch (expected `{}`, found `{}`)",
                expected.canonical_label(),
                found.canonical_label()
            ),
            Self::PolicyChanged {
                field,
                baseline,
                current,
            } => write!(
                f,
                "device demand policy `{field}` changed ({baseline} -> {current})"
            ),
            Self::PackageHasNoEntryOrTest => {
                f.write_str("package has no entry or test root; external callers are unknown")
            }
            Self::UnresolvedImportDemand { caller, call } => write!(
                f,
                "unresolved import demand `{call}` in `{}`",
                caller.canonical_label()
            ),
            Self::MissingProviderModule { caller, provider } => write!(
                f,
                "missing provider summary `{}` referenced by `{}`",
                provider.canonical_label(),
                caller.canonical_label()
            ),
            Self::MissingCallerSummary { module } => {
                write!(
                    f,
                    "missing caller demand summary for `{}`",
                    module.canonical_label()
                )
            }
            Self::UntrackedDependency { detail } => {
                write!(f, "untracked dependency: {detail}")
            }
            Self::QualificationRefused { count } => {
                write!(f, "qualification refused with {count} diagnostic(s)")
            }
            Self::UnsupportedEvidence { detail } => {
                write!(f, "unsupported device demand evidence: {detail}")
            }
        }
    }
}

/// Completeness verdict for persisted caller-driven device demand evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum DemandEvidenceState {
    /// Every local demand edge and policy input is completely tracked and proven.
    Complete,
    /// Evidence is incomplete or outside this eligibility class; reuse must fall back.
    Incomplete {
        /// Sorted, deduplicated fallback reasons.
        reasons: Vec<DemandFallbackReason>,
    },
}

impl DemandEvidenceState {
    /// Returns `true` when demand evidence is complete and eligible for incremental planning.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self, Self::Complete)
    }

    fn from_reasons(mut reasons: Vec<DemandFallbackReason>) -> Self {
        reasons.sort();
        reasons.dedup();
        if reasons.is_empty() {
            Self::Complete
        } else {
            Self::Incomplete { reasons }
        }
    }
}

/// Persisted snapshot of caller-driven device demands, reverse dependencies, selected clones,
/// applied call rewrites, policy profile, and refusals for one qualified package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceDemandSnapshot {
    /// Schema version ([`DEVICE_DEMAND_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Root package instance identity.
    pub package: PackageInstanceId,
    /// Device and numerical qualification policy profile active when captured.
    pub policy: DeviceDemandPolicyProfile,
    /// Whether the package contained an entry point or test root.
    pub has_package_entry: bool,
    /// Completeness verdict for this snapshot's demand evidence.
    pub evidence_state: DemandEvidenceState,
    /// Per-module direct caller demand summaries used for incremental fixed-point recompute.
    #[serde(with = "map_as_entries")]
    pub module_summaries: BTreeMap<LogicalModuleId, ModuleDeviceDemandSummary>,
    /// Effective cross-module device demand edges `(caller, (provider, export_name))`.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub device_demand_edges: BTreeSet<(LogicalModuleId, DemandTargetExport)>,
    /// Effective cross-module host demand edges `(caller, (provider, export_name))`.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub host_demand_edges: BTreeSet<(LogicalModuleId, DemandTargetExport)>,
    /// Reverse-dependency map: `(provider, export_name) -> callers demanding it in device context`.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub provider_device_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>>,
    /// Reverse-dependency map: `(provider, export_name) -> callers demanding it in host context`.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub provider_host_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>>,
    /// Effective external device helper exports per provider module.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub external_device_helpers: BTreeMap<LogicalModuleId, BTreeSet<String>>,
    /// Effective external host helper exports per provider module.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub external_host_helpers: BTreeMap<LogicalModuleId, BTreeSet<String>>,
    /// Synthesized device clone identities per module.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub module_clones: BTreeMap<LogicalModuleId, Vec<DeviceCloneIdentity>>,
    /// Applied cross-module device call rewrites per caller module.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub call_rewrites: BTreeMap<LogicalModuleId, Vec<DeviceCallRewriteRecord>>,
    /// Caller function names forced into cloning because they call a cloned import.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub force_clone_seeds: BTreeMap<LogicalModuleId, BTreeSet<String>>,
    /// Refusal diagnostic summaries recorded when qualification returned `Err`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refusals: Vec<DeviceRefusalRecord>,
    /// Domain-separated SHA-256 digest binding every field above (excluding this field).
    pub snapshot_digest: Sha256Hex,
}

impl DeviceDemandSnapshot {
    /// Compute the deterministic SHA-256 digest covering all snapshot fields except
    /// `snapshot_digest`.
    #[must_use]
    pub fn compute_snapshot_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(DEVICE_DEMAND_SNAPSHOT_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, &self.package.canonical_label());
        hash_len_prefixed_str(&mut hasher, self.policy.digest().as_str());
        hasher.update(&[u8::from(self.has_package_entry)]);
        match &self.evidence_state {
            DemandEvidenceState::Complete => hasher.update(&[1]),
            DemandEvidenceState::Incomplete { reasons } => {
                hasher.update(&[0]);
                hasher.update(&(reasons.len() as u64).to_be_bytes());
                for reason in reasons {
                    hash_len_prefixed_str(&mut hasher, &reason.to_string());
                }
            }
        }
        hasher.update(&(self.module_summaries.len() as u64).to_be_bytes());
        for (module, summary) in &self.module_summaries {
            hash_len_prefixed_str(&mut hasher, &module.canonical_label());
            hash_module_summary(&mut hasher, summary);
        }
        hash_edge_set(&mut hasher, &self.device_demand_edges);
        hash_edge_set(&mut hasher, &self.host_demand_edges);
        hash_reverse_map(&mut hasher, &self.provider_device_demanders);
        hash_reverse_map(&mut hasher, &self.provider_host_demanders);
        hash_module_name_sets(&mut hasher, &self.external_device_helpers);
        hash_module_name_sets(&mut hasher, &self.external_host_helpers);
        hash_clones_map(&mut hasher, &self.module_clones);
        hash_rewrites_map(&mut hasher, &self.call_rewrites);
        hash_module_name_sets(&mut hasher, &self.force_clone_seeds);
        hasher.update(&(self.refusals.len() as u64).to_be_bytes());
        for refusal in &self.refusals {
            hash_optional_str(&mut hasher, refusal.code.as_deref());
            hash_optional_str(&mut hasher, refusal.reason.as_deref());
            hash_optional_str(&mut hasher, refusal.file.as_deref());
            hash_len_prefixed_str(&mut hasher, &refusal.message);
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Recompute and verify `snapshot_digest`.
    #[must_use]
    pub fn verify_digest(&self) -> bool {
        self.snapshot_digest == self.compute_snapshot_digest()
    }

    /// Mark this snapshot's evidence as incomplete with `reason` and refresh `snapshot_digest`.
    #[must_use]
    pub fn with_incomplete_evidence(mut self, reason: DemandFallbackReason) -> Self {
        let mut reasons = match self.evidence_state {
            DemandEvidenceState::Complete => Vec::new(),
            DemandEvidenceState::Incomplete { reasons } => reasons,
        };
        reasons.push(reason);
        self.evidence_state = DemandEvidenceState::from_reasons(reasons);
        self.snapshot_digest = self.compute_snapshot_digest();
        self
    }

    /// Encode this snapshot as deterministic canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns a serialization error string if encoding fails.
    pub fn to_canonical_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|err| err.to_string())
    }

    /// Decode a snapshot from canonical JSON without suppressing digest mismatches.
    ///
    /// # Errors
    ///
    /// Returns a deserialization error string if decoding fails.
    pub fn from_canonical_json(raw: &str) -> Result<Self, String> {
        serde_json::from_str(raw).map_err(|err| err.to_string())
    }
}

/// Pure output of fixed-point demand recomputation over per-module summaries.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecomputedDemands {
    /// Whether at least one module in the package owns an entry or test root.
    pub has_package_entry: bool,
    /// Effective cross-module device demand edges `(caller, (provider, export_name))`.
    pub device_demand_edges: BTreeSet<(LogicalModuleId, DemandTargetExport)>,
    /// Effective cross-module host demand edges `(caller, (provider, export_name))`.
    pub host_demand_edges: BTreeSet<(LogicalModuleId, DemandTargetExport)>,
    /// Reverse-dependency map for device-context demands.
    pub provider_device_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>>,
    /// Reverse-dependency map for host-context demands.
    pub provider_host_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>>,
    /// Effective external device helper exports per provider module.
    pub external_device_helpers: BTreeMap<LogicalModuleId, BTreeSet<String>>,
    /// Effective external host helper exports per provider module.
    pub external_host_helpers: BTreeMap<LogicalModuleId, BTreeSet<String>>,
}

/// Required action for one provider module's device clone set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProviderCloneAction {
    /// Neither device nor host demand sets nor demander counts changed.
    Unchanged,
    /// Demander count changed (for example one of two device callers stopped calling the helper),
    /// yet every previously demanded export remains demanded, so existing clones are retained.
    RetainExistingClone {
        /// Map from retained export name to `(previous_demanders, remaining_demanders)`.
        retained: BTreeMap<String, (usize, usize)>,
    },
    /// New external device or host demand appeared; provider must be requalified to synthesize
    /// clones or adjust float widening.
    RequalifyForAddedDemand {
        /// Exports newly demanded in device context.
        added_device_exports: BTreeSet<String>,
        /// Exports newly demanded in host context.
        added_host_exports: BTreeSet<String>,
    },
    /// The last external device or host use disappeared; provider must be requalified to drop
    /// obsolete device clones.
    RequalifyToRemoveObsoleteClone {
        /// Exports whose last device caller disappeared.
        removed_device_exports: BTreeSet<String>,
        /// Exports whose last host caller disappeared.
        removed_host_exports: BTreeSet<String>,
    },
    /// Some exports gained demand while others lost their last demand.
    RequalifyMixedDemandChange {
        /// Exports newly demanded in device context.
        added_device_exports: BTreeSet<String>,
        /// Exports whose last device caller disappeared.
        removed_device_exports: BTreeSet<String>,
        /// Exports newly demanded in host context.
        added_host_exports: BTreeSet<String>,
        /// Exports whose last host caller disappeared.
        removed_host_exports: BTreeSet<String>,
    },
}

/// Per-provider demand change summary produced by [`plan_device_demand_invalidation`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderDemandDelta {
    /// Provider logical module identity.
    pub provider: LogicalModuleId,
    /// Required clone action for this provider.
    pub action: ProviderCloneAction,
    /// `true` when this provider must be requalified cleanly.
    pub must_requalify: bool,
    /// Exports whose device demand remained active across a demander-set change
    /// (`export -> (previous_count, current_count)`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub retained_exports: BTreeMap<String, (usize, usize)>,
    /// Newly added external device helper exports.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub added_device_exports: BTreeSet<String>,
    /// Removed external device helper exports (last device use removed).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed_device_exports: BTreeSet<String>,
    /// Newly added external host helper exports.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub added_host_exports: BTreeSet<String>,
    /// Removed external host helper exports.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed_host_exports: BTreeSet<String>,
}

/// Fail-closed reuse verdict from [`plan_device_demand_invalidation`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
pub enum DeviceDemandReuseVerdict {
    /// Demand evidence is complete and policy matches; targeted invalidation is sound.
    Incremental,
    /// Evidence cannot prove equivalence; run full fresh package qualification.
    FullFallback {
        /// Sorted, deduplicated fallback reasons.
        reasons: Vec<DemandFallbackReason>,
    },
}

impl DeviceDemandReuseVerdict {
    /// Returns `true` when targeted incremental invalidation is permitted.
    #[must_use]
    pub const fn is_incremental(&self) -> bool {
        matches!(self, Self::Incremental)
    }

    /// Returns `true` when conservative full fallback is required.
    #[must_use]
    pub const fn is_full_fallback(&self) -> bool {
        matches!(self, Self::FullFallback { .. })
    }

    /// Borrow fallback reasons when [`Self::FullFallback`] was returned.
    #[must_use]
    pub fn reasons(&self) -> &[DemandFallbackReason] {
        match self {
            Self::Incremental => &[],
            Self::FullFallback { reasons } => reasons,
        }
    }
}

/// Complete invalidation plan for caller-driven device demand changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceDemandInvalidationPlan {
    /// Overall reuse verdict ([`DeviceDemandReuseVerdict::Incremental`] or `FullFallback`).
    pub verdict: DeviceDemandReuseVerdict,
    /// Callers whose demand summaries were freshly recomputed.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub recomputed_callers: BTreeSet<LogicalModuleId>,
    /// Unchanged provider modules whose clone sets/specialization MUST be requalified.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub invalidated_providers: BTreeSet<LogicalModuleId>,
    /// Provider modules whose existing device clones are retained despite caller edits.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub retained_clone_providers: BTreeSet<LogicalModuleId>,
    /// Caller modules whose cross-module device call rewrites must be refreshed.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub affected_rewrite_callers: BTreeSet<LogicalModuleId>,
    /// Detailed delta for every provider whose demand or demander set changed.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub provider_deltas: BTreeMap<LogicalModuleId, ProviderDemandDelta>,
    /// Recomputed effective device demand edges.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub recomputed_device_edges: BTreeSet<(LogicalModuleId, DemandTargetExport)>,
    /// Recomputed effective host demand edges.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub recomputed_host_edges: BTreeSet<(LogicalModuleId, DemandTargetExport)>,
    /// Recomputed reverse-dependency map for device-context demands.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub recomputed_provider_device_demanders:
        BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>>,
    /// Recomputed reverse-dependency map for host-context demands.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub recomputed_provider_host_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>>,
    /// Recomputed external device helper exports per provider.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub recomputed_external_device_helpers: BTreeMap<LogicalModuleId, BTreeSet<String>>,
    /// Recomputed external host helper exports per provider.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "map_as_entries"
    )]
    pub recomputed_external_host_helpers: BTreeMap<LogicalModuleId, BTreeSet<String>>,
}

/// Reconciliation audit comparing a [`DeviceDemandInvalidationPlan`] against a forced-clean
/// qualification snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceDemandAudit {
    /// Providers whose clone set actually differed between baseline and clean qualification.
    pub clone_changed_providers: BTreeSet<LogicalModuleId>,
    /// Providers whose external demand sets actually differed between baseline and clean.
    pub demand_changed_providers: BTreeSet<LogicalModuleId>,
    /// Callers whose applied cross-module call rewrites actually differed.
    pub rewrite_changed_callers: BTreeSet<LogicalModuleId>,
    /// Providers that changed in clean qualification without being invalidated (MUST be empty).
    pub missed_provider_invalidations: BTreeSet<LogicalModuleId>,
    /// Callers whose rewrites changed in clean qualification without being flagged (MUST be empty).
    pub missed_rewrite_callers: BTreeSet<LogicalModuleId>,
    /// Whether baseline and clean qualification had identical refusal lists.
    pub refusals_match: bool,
    /// Whether every recomputed demand edge and external helper set matched clean qualification.
    pub demands_match_clean: bool,
}

impl DeviceDemandAudit {
    /// Returns `true` when the plan had zero missed invalidations, zero missed rewrite updates,
    /// and (when incremental) exact agreement with the clean qualification demand graph.
    #[must_use]
    pub fn is_sound(&self, verdict: &DeviceDemandReuseVerdict) -> bool {
        if verdict.is_full_fallback() {
            return true;
        }
        self.missed_provider_invalidations.is_empty()
            && self.missed_rewrite_callers.is_empty()
            && self.demands_match_clean
    }
}

fn build_module_id_map(
    program: &AnalyzedProgram,
) -> Result<(PackageInstanceId, BTreeMap<ModuleId, LogicalModuleId>), String> {
    let package_name = program
        .spec
        .package_root
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("package");
    let package = PackageInstanceId::new(package_name, "0.0.0-local", "root")
        .map_err(|err| format!("invalid package instance `{package_name}`: {err}"))?;
    let map = build_module_id_map_for_package(&package, program)?;
    Ok((package, map))
}

fn build_module_id_map_for_package(
    package: &PackageInstanceId,
    program: &AnalyzedProgram,
) -> Result<BTreeMap<ModuleId, LogicalModuleId>, String> {
    let mut map = BTreeMap::new();
    for (mod_id, node) in &program.nodes {
        let rel = node
            .path
            .strip_prefix(&program.spec.package_root)
            .unwrap_or(&node.path);
        let rel_norm = normalize_source_path(&rel.to_string_lossy().replace('\\', "/"))
            .map_err(|err| format!("invalid module path `{}`: {err}", node.path.display()))?;
        let logical = LogicalModuleId::new(package.clone(), rel_norm)
            .map_err(|err| format!("invalid logical module `{}`: {err}", node.path.display()))?;
        map.insert(mod_id.clone(), logical);
    }
    Ok(map)
}

fn convert_raw_module_summary(
    module_id: &ModuleId,
    raw: &RawModuleCallerDemand,
    logical_map: &BTreeMap<ModuleId, LogicalModuleId>,
) -> Result<ModuleDeviceDemandSummary, String> {
    let Some(logical) = logical_map.get(module_id).cloned() else {
        return Err(format!("missing logical module id for `{module_id:?}`"));
    };

    let map_edge_set =
        |edges: &BTreeSet<(ModuleId, String)>| -> Result<BTreeSet<DemandTargetExport>, String> {
            let mut out = BTreeSet::new();
            for (target_mod, export_name) in edges {
                let target_logical = logical_map
                    .get(target_mod)
                    .cloned()
                    .ok_or_else(|| format!("unresolved target module `{target_mod:?}`"))?;
                out.insert(DemandTargetExport::new(target_logical, export_name.clone()));
            }
            Ok(out)
        };

    let own_device_demands = map_edge_set(&raw.own_device_demands)?;
    let own_host_demands = map_edge_set(&raw.own_host_demands)?;

    let mut device_forwarding = BTreeMap::new();
    for (fn_name, targets) in &raw.device_forwarding {
        device_forwarding.insert(fn_name.clone(), map_edge_set(targets)?);
    }
    let mut host_forwarding = BTreeMap::new();
    for (fn_name, targets) in &raw.host_forwarding {
        host_forwarding.insert(fn_name.clone(), map_edge_set(targets)?);
    }

    Ok(ModuleDeviceDemandSummary {
        module: logical,
        has_local_entry_or_test: raw.has_local_entry_or_test,
        local_device_roots: raw.local_device_roots.clone(),
        kernel_functions: raw.kernel_functions.clone(),
        own_device_demands,
        own_host_demands,
        device_forwarding,
        host_forwarding,
        unresolved_import_calls: raw.unresolved_import_calls.clone(),
    })
}

fn convert_module_summary(
    module_id: &ModuleId,
    logical_map: &BTreeMap<ModuleId, LogicalModuleId>,
    program: &AnalyzedProgram,
) -> Result<ModuleDeviceDemandSummary, String> {
    let Some(node) = program.nodes.get(module_id) else {
        return Err(format!("missing analyzed node for `{module_id:?}`"));
    };
    let local_edges = program.imports.local_edges(module_id);
    let raw = collect_module_caller_demand(&node.analysis, local_edges);
    convert_raw_module_summary(module_id, &raw, logical_map)
}

/// Extract a single module's direct caller demand summary from a freshly analyzed package.
///
/// # Errors
///
/// Returns an error string if the module path cannot be normalized or a target module id is absent.
pub fn extract_module_demand_summary(
    program: &AnalyzedProgram,
    module_id: &ModuleId,
) -> Result<ModuleDeviceDemandSummary, String> {
    let (_, logical_map) = build_module_id_map(program)?;
    convert_module_summary(module_id, &logical_map, program)
}

/// Extract a single module's direct caller demand summary bound to an explicit [`PackageInstanceId`].
///
/// # Errors
///
/// Returns an error string if the module path cannot be normalized or a target module id is absent.
pub fn extract_module_demand_summary_for_package(
    package: &PackageInstanceId,
    program: &AnalyzedProgram,
    module_id: &ModuleId,
) -> Result<ModuleDeviceDemandSummary, String> {
    let logical_map = build_module_id_map_for_package(package, program)?;
    convert_module_summary(module_id, &logical_map, program)
}

/// Extract all modules' direct caller demand summaries bound to an explicit [`PackageInstanceId`].
///
/// # Errors
///
/// Returns an error string if any module path cannot be normalized or a target module id is absent.
pub fn extract_all_module_demand_summaries_for_package(
    package: &PackageInstanceId,
    program: &AnalyzedProgram,
) -> Result<BTreeMap<LogicalModuleId, ModuleDeviceDemandSummary>, String> {
    let logical_map = build_module_id_map_for_package(package, program)?;
    let mut out = BTreeMap::new();
    for mod_id in program.nodes.keys() {
        let summary = convert_module_summary(mod_id, &logical_map, program)?;
        out.insert(summary.module.clone(), summary);
    }
    Ok(out)
}

/// Capture a complete, digest-signed [`DeviceDemandSnapshot`] from an analyzed package and the
/// report emitted by [`crate::qualify::qualify_program_with_report`].
///
/// # Errors
///
/// Returns an error string if any module path cannot be normalized to a [`LogicalModuleId`].
pub fn capture_device_demand_snapshot(
    program: &AnalyzedProgram,
    config: &Config,
    report: &QualificationDeviceReport,
) -> Result<DeviceDemandSnapshot, String> {
    let (package, logical_map) = build_module_id_map(program)?;
    capture_device_demand_snapshot_inner(package, logical_map, program, config, report)
}

/// Capture a complete, digest-signed [`DeviceDemandSnapshot`] bound to an explicit
/// [`PackageInstanceId`].
///
/// # Errors
///
/// Returns an error string if any module path cannot be normalized to a [`LogicalModuleId`].
pub fn capture_device_demand_snapshot_for_package(
    package: PackageInstanceId,
    program: &AnalyzedProgram,
    config: &Config,
    report: &QualificationDeviceReport,
) -> Result<DeviceDemandSnapshot, String> {
    let logical_map = build_module_id_map_for_package(&package, program)?;
    capture_device_demand_snapshot_inner(package, logical_map, program, config, report)
}

/// Capture a read-only [`DeviceDemandSnapshot`] only when `program` contains device roots,
/// `kernel` functions, or caller-driven device demand edges.
///
/// Returns `Ok(None)` for pure host packages so non-device Wasm packages incur no false fallback
/// from external host library calls (such as `norma:console`).
///
/// # Errors
///
/// Returns an error string if any module path cannot be normalized to a [`LogicalModuleId`].
pub fn capture_device_demand_snapshot_if_applicable(
    package: PackageInstanceId,
    program: &AnalyzedProgram,
    config: &Config,
) -> Result<Option<DeviceDemandSnapshot>, String> {
    let report = crate::qualify::collect_readonly_device_demand_report(program);
    let has_device = !report.device_demand_edges.is_empty()
        || !report.external_device_helpers.is_empty()
        || report.module_demands.values().any(|raw| {
            !raw.local_device_roots.is_empty()
                || !raw.kernel_functions.is_empty()
                || !raw.own_device_demands.is_empty()
        });
    if !has_device {
        return Ok(None);
    }
    capture_device_demand_snapshot_for_package(package, program, config, &report).map(Some)
}

fn capture_device_demand_snapshot_inner(
    package: PackageInstanceId,
    logical_map: BTreeMap<ModuleId, LogicalModuleId>,
    program: &AnalyzedProgram,
    config: &Config,
    report: &QualificationDeviceReport,
) -> Result<DeviceDemandSnapshot, String> {
    let policy = DeviceDemandPolicyProfile::from_config(config);

    let mut module_summaries = BTreeMap::new();
    let mut incomplete_reasons = Vec::new();
    for mod_id in program.nodes.keys() {
        let summary = if let Some(raw) = report.module_demands.get(mod_id) {
            convert_raw_module_summary(mod_id, raw, &logical_map)?
        } else {
            convert_module_summary(mod_id, &logical_map, program)?
        };
        for call in &summary.unresolved_import_calls {
            incomplete_reasons.push(DemandFallbackReason::UnresolvedImportDemand {
                caller: summary.module.clone(),
                call: call.clone(),
            });
        }
        module_summaries.insert(summary.module.clone(), summary);
    }

    if !report.has_package_entry {
        incomplete_reasons.push(DemandFallbackReason::PackageHasNoEntryOrTest);
    }
    if !report.refusals.is_empty() {
        incomplete_reasons.push(DemandFallbackReason::QualificationRefused {
            count: report.refusals.len(),
        });
    }

    let mut device_demand_edges = BTreeSet::new();
    let mut provider_device_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>> =
        BTreeMap::new();
    for (caller_mod, provider_mod, export_name) in &report.device_demand_edges {
        if let (Some(caller), Some(provider)) = (
            logical_map.get(caller_mod).cloned(),
            logical_map.get(provider_mod).cloned(),
        ) {
            let target = DemandTargetExport::new(provider, export_name.clone());
            provider_device_demanders
                .entry(target.clone())
                .or_default()
                .insert(caller.clone());
            device_demand_edges.insert((caller, target));
        }
    }

    let mut host_demand_edges = BTreeSet::new();
    let mut provider_host_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>> =
        BTreeMap::new();
    for (caller_mod, provider_mod, export_name) in &report.host_demand_edges {
        if let (Some(caller), Some(provider)) = (
            logical_map.get(caller_mod).cloned(),
            logical_map.get(provider_mod).cloned(),
        ) {
            let target = DemandTargetExport::new(provider, export_name.clone());
            provider_host_demanders
                .entry(target.clone())
                .or_default()
                .insert(caller.clone());
            host_demand_edges.insert((caller, target));
        }
    }

    let mut external_device_helpers = BTreeMap::new();
    for (mod_id, names) in &report.external_device_helpers {
        if let Some(logical) = logical_map.get(mod_id).cloned()
            && !names.is_empty()
        {
            external_device_helpers.insert(logical, names.clone());
        }
    }

    let mut external_host_helpers = BTreeMap::new();
    for (mod_id, names) in &report.external_host_helpers {
        if let Some(logical) = logical_map.get(mod_id).cloned()
            && !names.is_empty()
        {
            external_host_helpers.insert(logical, names.clone());
        }
    }

    let mut module_clones = BTreeMap::new();
    for (mod_id, clones) in &report.module_clones {
        if let Some(logical) = logical_map.get(mod_id).cloned()
            && !clones.is_empty()
        {
            let mut records: Vec<DeviceCloneIdentity> =
                clones.iter().map(DeviceCloneIdentity::from).collect();
            records.sort();
            records.dedup();
            module_clones.insert(logical, records);
        }
    }

    let mut call_rewrites = BTreeMap::new();
    for (mod_id, rewrites) in &report.call_rewrites {
        if let Some(logical) = logical_map.get(mod_id).cloned()
            && !rewrites.is_empty()
        {
            let mut records: Vec<DeviceCallRewriteRecord> =
                rewrites.iter().map(DeviceCallRewriteRecord::from).collect();
            records.sort();
            records.dedup();
            call_rewrites.insert(logical, records);
        }
    }

    let mut force_clone_seeds = BTreeMap::new();
    for (mod_id, seeds) in &report.force_clone_seeds {
        if let Some(logical) = logical_map.get(mod_id).cloned()
            && !seeds.is_empty()
        {
            force_clone_seeds.insert(logical, seeds.clone());
        }
    }

    let refusals: Vec<DeviceRefusalRecord> = report
        .refusals
        .iter()
        .map(DeviceRefusalRecord::from)
        .collect();

    let mut snapshot = DeviceDemandSnapshot {
        schema_version: DEVICE_DEMAND_SCHEMA_VERSION,
        package,
        policy,
        has_package_entry: report.has_package_entry,
        evidence_state: DemandEvidenceState::from_reasons(incomplete_reasons),
        module_summaries,
        device_demand_edges,
        host_demand_edges,
        provider_device_demanders,
        provider_host_demanders,
        external_device_helpers,
        external_host_helpers,
        module_clones,
        call_rewrites,
        force_clone_seeds,
        refusals,
        snapshot_digest: Sha256Hex::of_bytes(b""),
    };
    snapshot.snapshot_digest = snapshot.compute_snapshot_digest();
    Ok(snapshot)
}

/// Recompute cross-module device and host demand edges and reverse-dependency sets purely from
/// recorded per-module summaries (no HIR needed for unchanged modules).
///
/// # Errors
///
/// Returns sorted, deduplicated [`DemandFallbackReason`] entries whenever the package lacks an
/// entry/test root, contains an unresolved import call, or references a missing provider summary.
pub fn recompute_effective_demands(
    summaries: &BTreeMap<LogicalModuleId, ModuleDeviceDemandSummary>,
) -> Result<RecomputedDemands, Vec<DemandFallbackReason>> {
    let has_package_entry = summaries.values().any(|s| s.has_local_entry_or_test);
    let mut errors = Vec::new();
    if !has_package_entry {
        errors.push(DemandFallbackReason::PackageHasNoEntryOrTest);
    }
    for summary in summaries.values() {
        for call in &summary.unresolved_import_calls {
            errors.push(DemandFallbackReason::UnresolvedImportDemand {
                caller: summary.module.clone(),
                call: call.clone(),
            });
        }
    }
    if !errors.is_empty() {
        errors.sort();
        errors.dedup();
        return Err(errors);
    }

    let mut device_demand_edges = BTreeSet::new();
    let mut device_active: BTreeMap<LogicalModuleId, BTreeSet<String>> = BTreeMap::new();
    for summary in summaries.values() {
        for target in &summary.own_device_demands {
            if !summaries.contains_key(&target.provider) {
                errors.push(DemandFallbackReason::MissingProviderModule {
                    caller: summary.module.clone(),
                    provider: target.provider.clone(),
                });
                continue;
            }
            device_demand_edges.insert((summary.module.clone(), target.clone()));
            device_active
                .entry(target.provider.clone())
                .or_default()
                .insert(target.export_name.clone());
        }
    }

    loop {
        let mut new_targets = Vec::new();
        for (mod_id, exports) in &device_active {
            let Some(summary) = summaries.get(mod_id) else {
                continue;
            };
            for export_name in exports {
                let Some(forwarded) = summary.device_forwarding.get(export_name) else {
                    continue;
                };
                for target in forwarded {
                    if !summaries.contains_key(&target.provider) {
                        errors.push(DemandFallbackReason::MissingProviderModule {
                            caller: mod_id.clone(),
                            provider: target.provider.clone(),
                        });
                        continue;
                    }
                    device_demand_edges.insert((mod_id.clone(), target.clone()));
                    new_targets.push((target.provider.clone(), target.export_name.clone()));
                }
            }
        }
        let mut changed = false;
        for (provider, export_name) in new_targets {
            changed |= device_active
                .entry(provider)
                .or_default()
                .insert(export_name);
        }
        if !changed {
            break;
        }
    }

    let mut host_demand_edges = BTreeSet::new();
    let mut host_active: BTreeMap<LogicalModuleId, BTreeSet<String>> = BTreeMap::new();
    for summary in summaries.values() {
        for target in &summary.own_host_demands {
            if !summaries.contains_key(&target.provider) {
                errors.push(DemandFallbackReason::MissingProviderModule {
                    caller: summary.module.clone(),
                    provider: target.provider.clone(),
                });
                continue;
            }
            host_demand_edges.insert((summary.module.clone(), target.clone()));
            host_active
                .entry(target.provider.clone())
                .or_default()
                .insert(target.export_name.clone());
        }
    }

    loop {
        let mut new_targets = Vec::new();
        for (mod_id, exports) in &host_active {
            let Some(summary) = summaries.get(mod_id) else {
                continue;
            };
            for export_name in exports {
                let Some(forwarded) = summary.host_forwarding.get(export_name) else {
                    continue;
                };
                for target in forwarded {
                    if !summaries.contains_key(&target.provider) {
                        errors.push(DemandFallbackReason::MissingProviderModule {
                            caller: mod_id.clone(),
                            provider: target.provider.clone(),
                        });
                        continue;
                    }
                    host_demand_edges.insert((mod_id.clone(), target.clone()));
                    new_targets.push((target.provider.clone(), target.export_name.clone()));
                }
            }
        }
        let mut changed = false;
        for (provider, export_name) in new_targets {
            changed |= host_active.entry(provider).or_default().insert(export_name);
        }
        if !changed {
            break;
        }
    }

    if !errors.is_empty() {
        errors.sort();
        errors.dedup();
        return Err(errors);
    }

    let mut provider_device_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>> =
        BTreeMap::new();
    for (caller, target) in &device_demand_edges {
        provider_device_demanders
            .entry(target.clone())
            .or_default()
            .insert(caller.clone());
    }

    let mut provider_host_demanders: BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>> =
        BTreeMap::new();
    for (caller, target) in &host_demand_edges {
        provider_host_demanders
            .entry(target.clone())
            .or_default()
            .insert(caller.clone());
    }

    let filter_external =
        |raw: BTreeMap<LogicalModuleId, BTreeSet<String>>| -> BTreeMap<LogicalModuleId, BTreeSet<String>> {
            let mut filtered = BTreeMap::new();
            for (mod_id, exports) in raw {
                let Some(summary) = summaries.get(&mod_id) else {
                    continue;
                };
                let kept: BTreeSet<String> = exports
                    .into_iter()
                    .filter(|name| {
                        !summary.local_device_roots.contains(name)
                            && !summary.kernel_functions.contains(name)
                    })
                    .collect();
                if !kept.is_empty() {
                    filtered.insert(mod_id, kept);
                }
            }
            filtered
        };

    Ok(RecomputedDemands {
        has_package_entry,
        device_demand_edges,
        host_demand_edges,
        provider_device_demanders,
        provider_host_demanders,
        external_device_helpers: filter_external(device_active),
        external_host_helpers: filter_external(host_active),
    })
}

fn full_fallback_plan(
    mut reasons: Vec<DemandFallbackReason>,
    recomputed_callers: BTreeSet<LogicalModuleId>,
) -> DeviceDemandInvalidationPlan {
    reasons.sort();
    reasons.dedup();
    DeviceDemandInvalidationPlan {
        verdict: DeviceDemandReuseVerdict::FullFallback { reasons },
        recomputed_callers,
        invalidated_providers: BTreeSet::new(),
        retained_clone_providers: BTreeSet::new(),
        affected_rewrite_callers: BTreeSet::new(),
        provider_deltas: BTreeMap::new(),
        recomputed_device_edges: BTreeSet::new(),
        recomputed_host_edges: BTreeSet::new(),
        recomputed_provider_device_demanders: BTreeMap::new(),
        recomputed_provider_host_demanders: BTreeMap::new(),
        recomputed_external_device_helpers: BTreeMap::new(),
        recomputed_external_host_helpers: BTreeMap::new(),
    }
}

/// Plan caller-driven device demand invalidation after updating one or more callers' summaries.
///
/// Unchanged modules keep their persisted summaries from `baseline`; only
/// `changed_caller_summaries` are replaced before re-running the pure in-memory demand
/// fixed-point. Any missing, tampered, incomplete, policy-mismatched, or untracked input fails
/// closed to [`DeviceDemandReuseVerdict::FullFallback`].
#[must_use]
pub fn plan_device_demand_invalidation(
    baseline: Option<&DeviceDemandSnapshot>,
    current_policy: &DeviceDemandPolicyProfile,
    changed_caller_summaries: &BTreeMap<LogicalModuleId, ModuleDeviceDemandSummary>,
    untracked_reasons: &[DemandFallbackReason],
) -> DeviceDemandInvalidationPlan {
    let recomputed_callers: BTreeSet<LogicalModuleId> =
        changed_caller_summaries.keys().cloned().collect();
    let mut fallback_reasons: Vec<DemandFallbackReason> = untracked_reasons.to_vec();

    let Some(base) = baseline else {
        fallback_reasons.push(DemandFallbackReason::MissingBaseline);
        return full_fallback_plan(fallback_reasons, recomputed_callers);
    };

    if base.schema_version != DEVICE_DEMAND_SCHEMA_VERSION {
        fallback_reasons.push(DemandFallbackReason::SchemaVersionMismatch {
            found: base.schema_version,
            expected: DEVICE_DEMAND_SCHEMA_VERSION,
        });
    }
    if !base.verify_digest() {
        fallback_reasons.push(DemandFallbackReason::SnapshotDigestMismatch);
    }
    if let DemandEvidenceState::Incomplete { reasons } = &base.evidence_state {
        fallback_reasons.extend(reasons.iter().cloned());
    }
    fallback_reasons.extend(base.policy.diff_reasons(current_policy));
    for (caller_id, summary) in changed_caller_summaries {
        if caller_id.package != base.package {
            fallback_reasons.push(DemandFallbackReason::PackageInstanceMismatch {
                expected: base.package.clone(),
                found: caller_id.package.clone(),
            });
        }
        if summary.module != *caller_id {
            fallback_reasons.push(DemandFallbackReason::UnsupportedEvidence {
                detail: format!(
                    "caller summary module `{}` did not match map key `{}`",
                    summary.module.canonical_label(),
                    caller_id.canonical_label()
                ),
            });
        }
    }

    if !fallback_reasons.is_empty() {
        return full_fallback_plan(fallback_reasons, recomputed_callers);
    }

    let mut merged = base.module_summaries.clone();
    for (caller_id, summary) in changed_caller_summaries {
        merged.insert(caller_id.clone(), summary.clone());
    }

    let recomputed = match recompute_effective_demands(&merged) {
        Ok(result) => result,
        Err(reasons) => return full_fallback_plan(reasons, recomputed_callers),
    };

    let mut all_providers: BTreeSet<LogicalModuleId> = BTreeSet::new();
    all_providers.extend(base.external_device_helpers.keys().cloned());
    all_providers.extend(recomputed.external_device_helpers.keys().cloned());
    all_providers.extend(base.external_host_helpers.keys().cloned());
    all_providers.extend(recomputed.external_host_helpers.keys().cloned());

    let empty_set: BTreeSet<String> = BTreeSet::new();
    let mut invalidated_providers = BTreeSet::new();
    let mut retained_clone_providers = BTreeSet::new();
    let mut provider_deltas = BTreeMap::new();

    for provider in all_providers {
        let base_dev = base
            .external_device_helpers
            .get(&provider)
            .unwrap_or(&empty_set);
        let cur_dev = recomputed
            .external_device_helpers
            .get(&provider)
            .unwrap_or(&empty_set);
        let base_host = base
            .external_host_helpers
            .get(&provider)
            .unwrap_or(&empty_set);
        let cur_host = recomputed
            .external_host_helpers
            .get(&provider)
            .unwrap_or(&empty_set);

        let added_device_exports: BTreeSet<String> =
            cur_dev.difference(base_dev).cloned().collect();
        let removed_device_exports: BTreeSet<String> =
            base_dev.difference(cur_dev).cloned().collect();
        let added_host_exports: BTreeSet<String> =
            cur_host.difference(base_host).cloned().collect();
        let removed_host_exports: BTreeSet<String> =
            base_host.difference(cur_host).cloned().collect();

        let mut retained_exports = BTreeMap::new();
        for export_name in base_dev.intersection(cur_dev) {
            let key = DemandTargetExport::new(provider.clone(), export_name.clone());
            let prev_count = base
                .provider_device_demanders
                .get(&key)
                .map_or(0, BTreeSet::len);
            let cur_count = recomputed
                .provider_device_demanders
                .get(&key)
                .map_or(0, BTreeSet::len);
            if prev_count != cur_count {
                retained_exports.insert(export_name.clone(), (prev_count, cur_count));
            }
        }

        let has_added = !added_device_exports.is_empty() || !added_host_exports.is_empty();
        let has_removed = !removed_device_exports.is_empty() || !removed_host_exports.is_empty();

        let (action, must_requalify) = match (has_added, has_removed) {
            (true, true) => (
                ProviderCloneAction::RequalifyMixedDemandChange {
                    added_device_exports: added_device_exports.clone(),
                    removed_device_exports: removed_device_exports.clone(),
                    added_host_exports: added_host_exports.clone(),
                    removed_host_exports: removed_host_exports.clone(),
                },
                true,
            ),
            (true, false) => (
                ProviderCloneAction::RequalifyForAddedDemand {
                    added_device_exports: added_device_exports.clone(),
                    added_host_exports: added_host_exports.clone(),
                },
                true,
            ),
            (false, true) => (
                ProviderCloneAction::RequalifyToRemoveObsoleteClone {
                    removed_device_exports: removed_device_exports.clone(),
                    removed_host_exports: removed_host_exports.clone(),
                },
                true,
            ),
            (false, false) => {
                if !retained_exports.is_empty() {
                    (
                        ProviderCloneAction::RetainExistingClone {
                            retained: retained_exports.clone(),
                        },
                        false,
                    )
                } else {
                    (ProviderCloneAction::Unchanged, false)
                }
            }
        };

        if must_requalify {
            invalidated_providers.insert(provider.clone());
        } else if !retained_exports.is_empty() {
            retained_clone_providers.insert(provider.clone());
        }

        if !matches!(action, ProviderCloneAction::Unchanged) {
            provider_deltas.insert(
                provider.clone(),
                ProviderDemandDelta {
                    provider,
                    action,
                    must_requalify,
                    retained_exports,
                    added_device_exports,
                    removed_device_exports,
                    added_host_exports,
                    removed_host_exports,
                },
            );
        }
    }

    let mut affected_rewrite_callers = BTreeSet::new();
    for (caller, target) in base
        .device_demand_edges
        .symmetric_difference(&recomputed.device_demand_edges)
    {
        affected_rewrite_callers.insert(caller.clone());
        if invalidated_providers.contains(&target.provider) {
            for existing_caller in recomputed
                .provider_device_demanders
                .get(target)
                .into_iter()
                .flatten()
            {
                affected_rewrite_callers.insert(existing_caller.clone());
            }
        }
    }
    for (caller, target) in &recomputed.device_demand_edges {
        if invalidated_providers.contains(&target.provider) {
            affected_rewrite_callers.insert(caller.clone());
        }
    }
    for (caller, target) in &base.device_demand_edges {
        if invalidated_providers.contains(&target.provider) {
            affected_rewrite_callers.insert(caller.clone());
        }
    }

    DeviceDemandInvalidationPlan {
        verdict: DeviceDemandReuseVerdict::Incremental,
        recomputed_callers,
        invalidated_providers,
        retained_clone_providers,
        affected_rewrite_callers,
        provider_deltas,
        recomputed_device_edges: recomputed.device_demand_edges,
        recomputed_host_edges: recomputed.host_demand_edges,
        recomputed_provider_device_demanders: recomputed.provider_device_demanders,
        recomputed_provider_host_demanders: recomputed.provider_host_demanders,
        recomputed_external_device_helpers: recomputed.external_device_helpers,
        recomputed_external_host_helpers: recomputed.external_host_helpers,
    }
}

/// Compare an incremental [`DeviceDemandInvalidationPlan`] against a forced-clean qualification
/// snapshot captured from the same edited package.
#[must_use]
pub fn reconcile_with_clean_qualification(
    plan: &DeviceDemandInvalidationPlan,
    baseline: &DeviceDemandSnapshot,
    clean: &DeviceDemandSnapshot,
) -> DeviceDemandAudit {
    let mut clone_changed_providers = BTreeSet::new();
    let all_clone_mods: BTreeSet<&LogicalModuleId> = baseline
        .module_clones
        .keys()
        .chain(clean.module_clones.keys())
        .collect();
    for mod_id in all_clone_mods {
        if baseline.module_clones.get(mod_id) != clean.module_clones.get(mod_id) {
            clone_changed_providers.insert(mod_id.clone());
        }
    }

    let mut demand_changed_providers = BTreeSet::new();
    let all_demand_mods: BTreeSet<&LogicalModuleId> = baseline
        .external_device_helpers
        .keys()
        .chain(clean.external_device_helpers.keys())
        .chain(baseline.external_host_helpers.keys())
        .chain(clean.external_host_helpers.keys())
        .collect();
    for mod_id in all_demand_mods {
        if baseline.external_device_helpers.get(mod_id) != clean.external_device_helpers.get(mod_id)
            || baseline.external_host_helpers.get(mod_id) != clean.external_host_helpers.get(mod_id)
        {
            demand_changed_providers.insert(mod_id.clone());
        }
    }

    let mut rewrite_changed_callers = BTreeSet::new();
    let all_rewrite_mods: BTreeSet<&LogicalModuleId> = baseline
        .call_rewrites
        .keys()
        .chain(clean.call_rewrites.keys())
        .collect();
    for mod_id in all_rewrite_mods {
        if baseline.call_rewrites.get(mod_id) != clean.call_rewrites.get(mod_id) {
            rewrite_changed_callers.insert(mod_id.clone());
        }
    }

    let missed_provider_invalidations: BTreeSet<LogicalModuleId> = clone_changed_providers
        .union(&demand_changed_providers)
        .filter(|provider| !plan.invalidated_providers.contains(*provider))
        .cloned()
        .collect();

    let missed_rewrite_callers: BTreeSet<LogicalModuleId> = rewrite_changed_callers
        .iter()
        .filter(|caller| !plan.affected_rewrite_callers.contains(*caller))
        .cloned()
        .collect();

    let demands_match_clean = plan.recomputed_device_edges == clean.device_demand_edges
        && plan.recomputed_host_edges == clean.host_demand_edges
        && plan.recomputed_provider_device_demanders == clean.provider_device_demanders
        && plan.recomputed_provider_host_demanders == clean.provider_host_demanders
        && plan.recomputed_external_device_helpers == clean.external_device_helpers
        && plan.recomputed_external_host_helpers == clean.external_host_helpers;

    DeviceDemandAudit {
        clone_changed_providers,
        demand_changed_providers,
        rewrite_changed_callers,
        missed_provider_invalidations,
        missed_rewrite_callers,
        refusals_match: baseline.refusals == clean.refusals,
        demands_match_clean,
    }
}

fn hash_optional_str(hasher: &mut handroll::Sha256, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, text);
        }
        None => hasher.update(&[0]),
    }
}

fn hash_str_set(hasher: &mut handroll::Sha256, set: &BTreeSet<String>) {
    hasher.update(&(set.len() as u64).to_be_bytes());
    for item in set {
        hash_len_prefixed_str(hasher, item);
    }
}

fn hash_target_set(hasher: &mut handroll::Sha256, set: &BTreeSet<DemandTargetExport>) {
    hasher.update(&(set.len() as u64).to_be_bytes());
    for target in set {
        hash_len_prefixed_str(hasher, &target.provider.canonical_label());
        hash_len_prefixed_str(hasher, &target.export_name);
    }
}

fn hash_module_summary(hasher: &mut handroll::Sha256, summary: &ModuleDeviceDemandSummary) {
    hash_len_prefixed_str(hasher, &summary.module.canonical_label());
    hasher.update(&[u8::from(summary.has_local_entry_or_test)]);
    hash_str_set(hasher, &summary.local_device_roots);
    hash_str_set(hasher, &summary.kernel_functions);
    hash_target_set(hasher, &summary.own_device_demands);
    hash_target_set(hasher, &summary.own_host_demands);
    hasher.update(&(summary.device_forwarding.len() as u64).to_be_bytes());
    for (name, targets) in &summary.device_forwarding {
        hash_len_prefixed_str(hasher, name);
        hash_target_set(hasher, targets);
    }
    hasher.update(&(summary.host_forwarding.len() as u64).to_be_bytes());
    for (name, targets) in &summary.host_forwarding {
        hash_len_prefixed_str(hasher, name);
        hash_target_set(hasher, targets);
    }
    hash_str_set(hasher, &summary.unresolved_import_calls);
}

fn hash_edge_set(
    hasher: &mut handroll::Sha256,
    edges: &BTreeSet<(LogicalModuleId, DemandTargetExport)>,
) {
    hasher.update(&(edges.len() as u64).to_be_bytes());
    for (caller, target) in edges {
        hash_len_prefixed_str(hasher, &caller.canonical_label());
        hash_len_prefixed_str(hasher, &target.provider.canonical_label());
        hash_len_prefixed_str(hasher, &target.export_name);
    }
}

fn hash_reverse_map(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<DemandTargetExport, BTreeSet<LogicalModuleId>>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (target, callers) in map {
        hash_len_prefixed_str(hasher, &target.provider.canonical_label());
        hash_len_prefixed_str(hasher, &target.export_name);
        hasher.update(&(callers.len() as u64).to_be_bytes());
        for caller in callers {
            hash_len_prefixed_str(hasher, &caller.canonical_label());
        }
    }
}

fn hash_module_name_sets(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<LogicalModuleId, BTreeSet<String>>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (module, names) in map {
        hash_len_prefixed_str(hasher, &module.canonical_label());
        hash_str_set(hasher, names);
    }
}

fn hash_clones_map(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<LogicalModuleId, Vec<DeviceCloneIdentity>>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (module, clones) in map {
        hash_len_prefixed_str(hasher, &module.canonical_label());
        hasher.update(&(clones.len() as u64).to_be_bytes());
        for clone in clones {
            hash_len_prefixed_str(hasher, &clone.orig_name);
            hash_len_prefixed_str(hasher, &clone.clone_name);
            hasher.update(&[u8::from(clone.exported_for_importers)]);
        }
    }
}

fn hash_rewrites_map(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<LogicalModuleId, Vec<DeviceCallRewriteRecord>>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (module, rewrites) in map {
        hash_len_prefixed_str(hasher, &module.canonical_label());
        hasher.update(&(rewrites.len() as u64).to_be_bytes());
        for rewrite in rewrites {
            hash_len_prefixed_str(hasher, &rewrite.binding);
            hash_len_prefixed_str(hasher, &rewrite.orig_export);
            hash_len_prefixed_str(hasher, &rewrite.clone_export);
        }
    }
}

#[cfg(test)]
#[path = "device_demand_test.rs"]
mod device_demand_test;
