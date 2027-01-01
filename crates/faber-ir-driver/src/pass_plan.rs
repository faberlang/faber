//! Immutable HIR pass-chain planning and preflight capability validation.
//!
//! Resolves an ordered sequence of HIR transformation passes and the selected
//! terminal target before the first transform, tier preparation, or cache lookup.
//!
//! Key invariants:
//! - Empty pass lists short-circuit immediately with zero discovery or probes.
//! - Resolved provider paths are authoritative; a failing provider never falls
//!   through to a lower-precedence provider.
//! - Capability queries are memoized per resolved provider within one planning
//!   invocation while preserving ordered stage occurrences (including duplicates).
//! - Subprocess capability probes enforce bounded stdout/stderr reads, strict
//!   UTF-8 checks, timeouts, and structured refusal parsing.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub use faber_cli::emitter_protocol::{
    Capabilities, Failure, HIR_CANONICAL_FORMAT, HostHirIdentity, HostTierSupport, NegotiatedTier,
    PASS_CAPABILITIES_VERB, PassCapabilities, PassDescriptorError, PassProviderIdentity,
    PassStageFailure, PassStageFailureKind, Refusal, Tier, TierRequest, canonical_external_target,
    discover, discover_in, discover_pass, discover_pass_in, in_process_emitter, in_process_pass,
    parse_refusals, plugin_exit_failure_status,
};

use faber_cli::exit_status;

/// Default wall-clock timeout for one external `capabilities` subprocess probe.
pub const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default maximum stdout byte count accepted from one `capabilities` probe.
pub const DEFAULT_MAX_CAPABILITIES_BYTES: usize = 1024 * 1024;

/// Default maximum stderr byte count captured from one `capabilities` probe.
pub const DEFAULT_MAX_STDERR_BYTES: usize = 256 * 1024;

/// Bounded I/O limits applied when probing plugin `capabilities`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeLimits {
    /// Maximum wall-clock duration allowed for an external `capabilities` process.
    pub timeout: Duration,
    /// Maximum stdout bytes accepted for a JSON capability descriptor.
    pub max_capabilities_bytes: usize,
    /// Maximum stderr bytes retained from a failing or refusing probe.
    pub max_stderr_bytes: usize,
}

impl Default for ProbeLimits {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_PROBE_TIMEOUT,
            max_capabilities_bytes: DEFAULT_MAX_CAPABILITIES_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        }
    }
}

/// Failure category returned when probing one pass provider's `capabilities`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassProbeErrorKind {
    /// Provider executable could not be spawned or linked pass was missing.
    SpawnFailed,
    /// Subprocess exceeded the configured `capabilities` timeout.
    Timeout,
    /// Subprocess or linked provider returned more bytes than `max_capabilities_bytes`.
    OversizedOutput,
    /// Capabilities stdout was not valid UTF-8.
    InvalidUtf8,
    /// Provider emitted structured refusal record(s) on stderr.
    Refusal,
    /// Provider exited non-zero without structured refusal records.
    ExecutionFailed,
    /// Capabilities JSON failed strict pass descriptor validation.
    InvalidDescriptor,
}

/// Actionable error returned by [`probe_pass_capabilities`] and [`probe_pass_capabilities_with_limits`].
#[derive(Debug)]
pub struct PassProbeError {
    /// Selected pass provider identity.
    pub provider: PassProviderIdentity,
    /// Failure category.
    pub kind: PassProbeErrorKind,
    /// Expected contract or wire requirement, when applicable.
    pub expected_contract: Option<String>,
    /// Actual observed outcome or contract summary, when applicable.
    pub actual_contract: Option<String>,
    /// Human-readable failure explanation.
    pub reason: String,
    /// Structured refusal records parsed from stderr.
    pub refusals: Vec<Refusal>,
    /// Verbatim non-refusal stderr lines captured from the provider.
    pub stderr_lines: Vec<String>,
    /// Protocol `sysexits.h`-style exit status class (`exit_status::*`).
    pub status: i32,
    /// Original descriptor error when `kind` is [`PassProbeErrorKind::InvalidDescriptor`].
    pub descriptor_error: Option<PassDescriptorError>,
}

impl PassProbeError {
    /// Convert this standalone probe failure into a stage-indexed [`PassStageFailure`].
    #[must_use]
    pub fn into_stage_failure(
        self,
        stage_index: usize,
        requested_pass: impl Into<String>,
    ) -> PassStageFailure {
        let requested_pass = requested_pass.into();
        if let Some(desc_err) = self.descriptor_error {
            return PassStageFailure::from_descriptor_error(
                stage_index,
                requested_pass,
                self.provider,
                desc_err,
            );
        }
        let kind = match self.kind {
            PassProbeErrorKind::Refusal => PassStageFailureKind::Refusal,
            PassProbeErrorKind::OversizedOutput
            | PassProbeErrorKind::InvalidUtf8
            | PassProbeErrorKind::InvalidDescriptor => PassStageFailureKind::InvalidDescriptor,
            PassProbeErrorKind::SpawnFailed
            | PassProbeErrorKind::Timeout
            | PassProbeErrorKind::ExecutionFailed => PassStageFailureKind::ExecutionFailed,
        };
        let reason = match self.kind {
            PassProbeErrorKind::Refusal => {
                if let Some(first) = self.refusals.first() {
                    format!(
                        "pass stage {stage_index} (`{requested_pass}`) refused by `{}`: [{}] {}",
                        self.provider.name, first.category, first.message
                    )
                } else {
                    self.reason
                }
            }
            _ => self.reason,
        };
        PassStageFailure {
            stage_index,
            requested_pass,
            provider: self.provider,
            kind,
            expected_contract: self.expected_contract,
            actual_contract: self.actual_contract,
            reason,
            refusals: self.refusals,
            stderr_lines: self.stderr_lines,
            status: self.status,
        }
    }

    /// Convert this probe error into the shared protocol [`Failure`].
    #[must_use]
    pub fn to_failure(&self) -> Failure {
        if let Some(first) = self.refusals.first() {
            return Failure::refusal(self.status, first);
        }
        Failure::new(self.status, self.to_string())
    }
}

impl fmt::Display for PassProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pass `{}`: {}", self.provider, self.reason)?;
        if let (Some(expected), Some(actual)) = (&self.expected_contract, &self.actual_contract) {
            write!(f, " (expected {expected}, got {actual})")?;
        }
        Ok(())
    }
}

impl std::error::Error for PassProbeError {}

/// One deduplicated, capability-validated pass provider in a [`PassPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPassProvider {
    /// Selected provider identity (name, path, linked vs external).
    pub identity: PassProviderIdentity,
    /// Validated capability descriptor returned by `capabilities`.
    pub capabilities: PassCapabilities,
}

/// One ordered stage occurrence in a [`PassPlan`].
///
/// Repeated pass requests (such as `A, B, A`) appear as distinct
/// `PlannedPassStage` entries pointing into [`PassPlan::providers`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedPassStage {
    /// Zero-based stage index in execution order.
    pub stage_index: usize,
    /// Exact pass name requested for this stage.
    pub requested_name: String,
    /// Index of the deduplicated provider in [`PassPlan::providers`].
    pub provider_index: usize,
    /// Canonical provider name from the resolved [`ResolvedPassProvider`].
    pub provider_name: String,
}

/// Validated terminal target selected to consume the final HIR output.
#[derive(Clone, Debug)]
pub enum PlannedTerminalTarget {
    /// Built-in HIR inspection sink (`--target hir`, single-unit only).
    BuiltinHir,
    /// Single-HIR-input external or linked emitter plugin.
    ExternalEmitter {
        /// Canonical target name (after CLI alias normalization).
        canonical_target: String,
        /// Selected emitter provider identity.
        identity: PassProviderIdentity,
        /// Validated emitter capability descriptor.
        capabilities: Box<Capabilities>,
        /// Negotiated HIR wire contract (canonical `format` or legacy `schema_version`).
        negotiated_hir: NegotiatedTier,
    },
}

/// Options controlling [`plan_hir_pass_chain_with`] resolution and validation.
#[derive(Clone, Debug)]
pub struct PassPlanOptions {
    /// Host HIR identity used to validate pass descriptors and terminal HIR compatibility.
    pub host: HostHirIdentity,
    /// Bounded protocol I/O limits for subprocess `capabilities` queries.
    pub probe_limits: ProbeLimits,
    /// Explicit pass search directories (bypasses ambient registry/HOME/PATH when `Some`).
    pub pass_search_dirs: Option<Vec<PathBuf>>,
    /// Explicit external emitter search directories (bypasses ambient registry/HOME/PATH when `Some`).
    pub emitter_search_dirs: Option<Vec<PathBuf>>,
}

impl Default for PassPlanOptions {
    fn default() -> Self {
        Self {
            host: HostHirIdentity::current(),
            probe_limits: ProbeLimits::default(),
            pass_search_dirs: None,
            emitter_search_dirs: None,
        }
    }
}

/// Immutable preflight plan of ordered HIR pass occurrences and terminal target.
#[derive(Clone, Debug)]
pub struct PassPlan {
    stages: Vec<PlannedPassStage>,
    providers: Vec<ResolvedPassProvider>,
    target_name: String,
    terminal: Option<PlannedTerminalTarget>,
    package: bool,
    host: HostHirIdentity,
    probe_count: usize,
}

impl PassPlan {
    /// Ordered stage occurrences (preserving requested order and duplicates).
    #[must_use]
    pub fn stages(&self) -> &[PlannedPassStage] {
        &self.stages
    }

    /// Deduplicated table of resolved and validated pass providers.
    #[must_use]
    pub fn providers(&self) -> &[ResolvedPassProvider] {
        &self.providers
    }

    /// Look up the [`ResolvedPassProvider`] for a [`PlannedPassStage`].
    #[must_use]
    pub fn provider(&self, stage: &PlannedPassStage) -> Option<&ResolvedPassProvider> {
        self.providers.get(stage.provider_index)
    }

    /// Look up a deduplicated [`ResolvedPassProvider`] by canonical provider name.
    #[must_use]
    pub fn provider_by_name(&self, name: &str) -> Option<&ResolvedPassProvider> {
        self.providers
            .iter()
            .find(|provider| provider.identity.name == name)
    }

    /// Requested terminal target spelling passed to the planner.
    #[must_use]
    pub fn target_name(&self) -> &str {
        &self.target_name
    }

    /// Validated terminal target (`None` when [`Self::is_empty`] short-circuited).
    #[must_use]
    pub fn terminal(&self) -> Option<&PlannedTerminalTarget> {
        self.terminal.as_ref()
    }

    /// Whether the planned pipeline operates in package mode (`true`) or unit mode (`false`).
    #[must_use]
    pub fn package(&self) -> bool {
        self.package
    }

    /// Host HIR identity against which this plan was validated.
    #[must_use]
    pub fn host(&self) -> HostHirIdentity {
        self.host
    }

    /// Whether zero pass stages were requested.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Number of ordered pass stage occurrences.
    #[must_use]
    pub fn len(&self) -> usize {
        self.stages.len()
    }

    /// Number of capability probes executed while building this plan.
    ///
    /// Equal to `0` for an empty pass list and `unique_passes + external_terminal`
    /// otherwise.
    #[must_use]
    pub fn probe_count(&self) -> usize {
        self.probe_count
    }
}

/// Failure category returned by [`plan_hir_pass_chain`] and [`plan_hir_pass_chain_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassPlanErrorKind {
    /// Requested pass name was invalid or no provider existed in precedence order.
    PassNotFound,
    /// Selected pass provider failed `capabilities` probing or contract validation.
    PassStage(PassStageFailureKind),
    /// Requested terminal target emitter could not be located.
    TerminalNotFound,
    /// Terminal target `capabilities` probe failed.
    TerminalProbeFailed,
    /// Terminal target is incompatible with HIR pass pipelines or requested package mode.
    TerminalIncompatible,
}

/// Rich actionable error produced during HIR pass-chain planning and preflight.
#[derive(Debug)]
pub struct PassPlanError {
    /// Failure category.
    pub kind: PassPlanErrorKind,
    /// Zero-based stage index for pass failures; `None` for terminal target failures.
    pub stage_index: Option<usize>,
    /// Requested pass name or terminal target spelling.
    pub requested_name: String,
    /// Selected provider identity when resolution succeeded before failing.
    pub provider: Option<PassProviderIdentity>,
    /// Expected contract description, when applicable.
    pub expected_contract: Option<String>,
    /// Actual contract or failure summary, when applicable.
    pub actual_contract: Option<String>,
    /// Human-readable failure explanation.
    pub reason: String,
    /// Underlying [`PassStageFailure`] when failure occurred at a pass stage.
    pub stage_failure: Option<Box<PassStageFailure>>,
    /// Protocol `sysexits.h`-style exit status class (`exit_status::*`).
    pub status: i32,
}

impl PassPlanError {
    #[allow(clippy::boxed_local)]
    fn from_stage_failure(failure: PassStageFailure) -> Self {
        Self {
            kind: PassPlanErrorKind::PassStage(failure.kind),
            stage_index: Some(failure.stage_index),
            requested_name: failure.requested_pass.clone(),
            provider: Some(failure.provider.clone()),
            expected_contract: failure.expected_contract.clone(),
            actual_contract: failure.actual_contract.clone(),
            reason: failure.reason.clone(),
            status: failure.status,
            stage_failure: Some(Box::new(failure)),
        }
    }

    /// Convert this planning failure into the shared protocol [`Failure`].
    #[must_use]
    pub fn to_failure(&self) -> Failure {
        if let Some(stage_failure) = &self.stage_failure {
            return stage_failure.to_failure();
        }
        Failure::new(self.status, self.to_string())
    }
}

impl fmt::Display for PassPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(stage_failure) = &self.stage_failure {
            return stage_failure.fmt(f);
        }
        match (self.stage_index, &self.provider) {
            (Some(stage_index), Some(provider)) => {
                write!(
                    f,
                    "pass stage {stage_index} (`{}` via {provider}): {}",
                    self.requested_name, self.reason
                )?;
            }
            (Some(stage_index), None) => {
                write!(
                    f,
                    "pass stage {stage_index} (`{}`): {}",
                    self.requested_name, self.reason
                )?;
            }
            (None, Some(provider)) => {
                write!(
                    f,
                    "terminal target `{}` (via {provider}): {}",
                    self.requested_name, self.reason
                )?;
            }
            (None, None) => {
                write!(
                    f,
                    "terminal target `{}`: {}",
                    self.requested_name, self.reason
                )?;
            }
        }
        if let (Some(expected), Some(actual)) = (&self.expected_contract, &self.actual_contract) {
            write!(f, " (expected {expected}, got {actual})")?;
        }
        Ok(())
    }
}

impl std::error::Error for PassPlanError {}

/// Probe one HIR pass provider's `capabilities` using default bounded protocol I/O limits.
///
/// Supports both linked in-process passes (`InProcessPass::capabilities_json()`) and external
/// `faber-pass-<name>` executables without falling back to any other provider.
///
/// # Errors
///
/// Returns [`PassProbeError`] on spawn failure, timeout, oversized output, invalid UTF-8,
/// nonzero exit, structured stderr refusal, or invalid pass capability JSON.
pub fn probe_pass_capabilities(
    provider: &PassProviderIdentity,
) -> Result<PassCapabilities, PassProbeError> {
    probe_pass_capabilities_with_limits(provider, ProbeLimits::default())
}

/// Probe one HIR pass provider's `capabilities` using explicit bounded protocol I/O limits.
///
/// # Errors
///
/// Returns [`PassProbeError`] on spawn failure, timeout, oversized output, invalid UTF-8,
/// nonzero exit, structured stderr refusal, or invalid pass capability JSON.
pub fn probe_pass_capabilities_with_limits(
    provider: &PassProviderIdentity,
    limits: ProbeLimits,
) -> Result<PassCapabilities, PassProbeError> {
    let stdout = probe_provider_capabilities_text(provider, PASS_CAPABILITIES_VERB, limits)
        .map_err(|err| err.into_pass_probe_error(provider.clone()))?;
    PassCapabilities::parse_str(&stdout).map_err(|desc_err| PassProbeError {
        provider: provider.clone(),
        kind: PassProbeErrorKind::InvalidDescriptor,
        expected_contract: desc_err.expected.clone(),
        actual_contract: desc_err.actual.clone(),
        reason: desc_err.message.clone(),
        refusals: Vec::new(),
        stderr_lines: Vec::new(),
        status: exit_status::CONFIG,
        descriptor_error: Some(desc_err),
    })
}

/// Probe one external or linked emitter's `capabilities` using bounded protocol I/O limits.
///
/// # Errors
///
/// Returns [`PassPlanError`] on spawn failure, timeout, oversized output, invalid UTF-8,
/// nonzero exit, structured stderr refusal, or malformed capability JSON.
pub fn probe_emitter_capabilities(
    provider: &PassProviderIdentity,
    expected_target: &str,
    limits: ProbeLimits,
) -> Result<Capabilities, PassPlanError> {
    let stdout = probe_provider_capabilities_text(provider, PASS_CAPABILITIES_VERB, limits)
        .map_err(|err| err.into_terminal_plan_error(expected_target, provider.clone()))?;
    serde_json::from_str::<Capabilities>(&stdout).map_err(|err| PassPlanError {
        kind: PassPlanErrorKind::TerminalProbeFailed,
        stage_index: None,
        requested_name: expected_target.to_owned(),
        provider: Some(provider.clone()),
        expected_contract: Some("valid emitter capabilities JSON descriptor".to_owned()),
        actual_contract: Some(format!("malformed capabilities JSON: {err}")),
        reason: format!(
            "invalid capabilities JSON from `{}`: {err}",
            provider.path.display()
        ),
        stage_failure: None,
        status: exit_status::CONFIG,
    })
}

/// Resolve and preflight an ordered HIR pass chain and terminal target using default options.
///
/// Short-circuits immediately with an empty [`PassPlan`] and zero discovery or probing when
/// `requested_passes` is empty.
///
/// # Errors
///
/// Returns [`PassPlanError`] naming the failing stage index (or terminal target), requested
/// name, selected provider identity, and expected-vs-actual contract.
pub fn plan_hir_pass_chain<S: AsRef<str>>(
    requested_passes: &[S],
    target: &str,
    package: bool,
) -> Result<PassPlan, PassPlanError> {
    plan_hir_pass_chain_with(
        requested_passes,
        target,
        package,
        &PassPlanOptions::default(),
    )
}

/// Resolve and preflight an ordered HIR pass chain and terminal target with explicit options.
///
/// Short-circuits immediately with an empty [`PassPlan`] and zero discovery or probing when
/// `requested_passes` is empty.
///
/// # Errors
///
/// Returns [`PassPlanError`] naming the failing stage index (or terminal target), requested
/// name, selected provider identity, and expected-vs-actual contract.
pub fn plan_hir_pass_chain_with<S: AsRef<str>>(
    requested_passes: &[S],
    target: &str,
    package: bool,
    options: &PassPlanOptions,
) -> Result<PassPlan, PassPlanError> {
    if requested_passes.is_empty() {
        return Ok(PassPlan {
            stages: Vec::new(),
            providers: Vec::new(),
            target_name: target.to_owned(),
            terminal: None,
            package,
            host: options.host,
            probe_count: 0,
        });
    }

    let mut discovered_by_name: BTreeMap<String, PassProviderIdentity> = BTreeMap::new();
    let mut provider_index_by_key: BTreeMap<(bool, PathBuf), usize> = BTreeMap::new();
    let mut providers: Vec<ResolvedPassProvider> = Vec::new();
    let mut stages: Vec<PlannedPassStage> = Vec::with_capacity(requested_passes.len());
    let mut probe_count = 0usize;

    for (stage_index, raw_name) in requested_passes.iter().enumerate() {
        let requested_name = raw_name.as_ref();
        let identity = if let Some(cached) = discovered_by_name.get(requested_name) {
            cached.clone()
        } else {
            let resolved = resolve_pass_identity(stage_index, requested_name, options)?;
            discovered_by_name.insert(requested_name.to_owned(), resolved.clone());
            resolved
        };

        let key = (identity.in_process, identity.path.clone());
        let provider_index = if let Some(&existing_index) = provider_index_by_key.get(&key) {
            let Some(existing) = providers.get(existing_index) else {
                return Err(PassPlanError {
                    kind: PassPlanErrorKind::PassNotFound,
                    stage_index: Some(stage_index),
                    requested_name: requested_name.to_owned(),
                    provider: Some(identity),
                    expected_contract: None,
                    actual_contract: None,
                    reason: "internal provider table index out of bounds".to_owned(),
                    stage_failure: None,
                    status: exit_status::SOFTWARE,
                });
            };
            existing
                .capabilities
                .validate_for_stage(
                    stage_index,
                    requested_name,
                    identity.clone(),
                    package,
                    options.host,
                )
                .map_err(PassPlanError::from_stage_failure)?;
            existing_index
        } else {
            probe_count += 1;
            let caps = probe_pass_capabilities_with_limits(&identity, options.probe_limits)
                .map_err(|err| {
                    PassPlanError::from_stage_failure(
                        err.into_stage_failure(stage_index, requested_name),
                    )
                })?;
            caps.validate_for_stage(
                stage_index,
                requested_name,
                identity.clone(),
                package,
                options.host,
            )
            .map_err(PassPlanError::from_stage_failure)?;
            let idx = providers.len();
            providers.push(ResolvedPassProvider {
                identity: identity.clone(),
                capabilities: caps,
            });
            provider_index_by_key.insert(key, idx);
            idx
        };

        stages.push(PlannedPassStage {
            stage_index,
            requested_name: requested_name.to_owned(),
            provider_index,
            provider_name: identity.name,
        });
    }

    let (terminal, terminal_probed) = plan_terminal_target(target, package, options)?;
    if terminal_probed {
        probe_count += 1;
    }

    Ok(PassPlan {
        stages,
        providers,
        target_name: target.to_owned(),
        terminal: Some(terminal),
        package,
        host: options.host,
        probe_count,
    })
}

fn resolve_pass_identity(
    stage_index: usize,
    requested_name: &str,
    options: &PassPlanOptions,
) -> Result<PassProviderIdentity, PassPlanError> {
    let path_result = match &options.pass_search_dirs {
        Some(dirs) => discover_pass_in(requested_name, dirs),
        None => discover_pass(requested_name),
    };
    let path = path_result.map_err(|err| PassPlanError {
        kind: PassPlanErrorKind::PassNotFound,
        stage_index: Some(stage_index),
        requested_name: requested_name.to_owned(),
        provider: None,
        expected_contract: Some(format!(
            "discovered pass `{requested_name}` (schema={}, shape={})",
            options.host.schema_version, options.host.shape_hash
        )),
        actual_contract: Some(err.clone()),
        reason: err,
        stage_failure: None,
        status: exit_status::UNAVAILABLE,
    })?;
    let identity = if options.pass_search_dirs.is_none() && in_process_pass(&path).is_some() {
        PassProviderIdentity::in_process(requested_name, path)
    } else {
        PassProviderIdentity::external(requested_name, path)
    };
    Ok(identity)
}

fn plan_terminal_target(
    target: &str,
    package: bool,
    options: &PassPlanOptions,
) -> Result<(PlannedTerminalTarget, bool), PassPlanError> {
    if super::emitter_plugin::is_builtin_target(target) {
        if target.eq_ignore_ascii_case("hir") {
            if package {
                return Err(PassPlanError {
                    kind: PassPlanErrorKind::TerminalIncompatible,
                    stage_index: None,
                    requested_name: target.to_owned(),
                    provider: None,
                    expected_contract: Some(
                        "terminal target supporting package mode (supports_package=true)"
                            .to_owned(),
                    ),
                    actual_contract: Some(
                        "built-in `hir` inspection sink (supports_package=false)".to_owned(),
                    ),
                    reason: "built-in `hir` inspection sink does not support package mode"
                        .to_owned(),
                    stage_failure: None,
                    status: exit_status::UNAVAILABLE,
                });
            }
            return Ok((PlannedTerminalTarget::BuiltinHir, false));
        }
        return Err(PassPlanError {
            kind: PassPlanErrorKind::TerminalIncompatible,
            stage_index: None,
            requested_name: target.to_owned(),
            provider: None,
            expected_contract: Some(
                "built-in `hir` inspection sink or single-HIR-input external/linked emitter"
                    .to_owned(),
            ),
            actual_contract: Some(format!("built-in non-HIR target `{target}`")),
            reason: format!(
                "terminal target `{target}` is a built-in non-HIR target and cannot follow HIR passes"
            ),
            stage_failure: None,
            status: exit_status::UNAVAILABLE,
        });
    }

    let canonical = canonical_external_target(target);
    let path_result = match &options.emitter_search_dirs {
        Some(dirs) => discover_in(canonical, dirs),
        None => discover(canonical),
    };
    let path = path_result.map_err(|err| PassPlanError {
        kind: PassPlanErrorKind::TerminalNotFound,
        stage_index: None,
        requested_name: target.to_owned(),
        provider: None,
        expected_contract: Some(format!(
            "discovered single-HIR-input emitter for target `{canonical}`"
        )),
        actual_contract: Some(err.clone()),
        reason: err,
        stage_failure: None,
        status: exit_status::UNAVAILABLE,
    })?;
    let identity = if options.emitter_search_dirs.is_none() && in_process_emitter(&path).is_some() {
        PassProviderIdentity::in_process(canonical, path)
    } else {
        PassProviderIdentity::external(canonical, path)
    };

    let caps = probe_emitter_capabilities(&identity, target, options.probe_limits)?;
    let negotiated_hir = validate_terminal_emitter_capabilities(
        target,
        canonical,
        &identity,
        &caps,
        package,
        options.host,
    )?;

    Ok((
        PlannedTerminalTarget::ExternalEmitter {
            canonical_target: canonical.to_owned(),
            identity,
            capabilities: Box::new(caps),
            negotiated_hir,
        },
        true,
    ))
}

fn validate_terminal_emitter_capabilities(
    requested_target: &str,
    canonical_target: &str,
    identity: &PassProviderIdentity,
    caps: &Capabilities,
    package: bool,
    host: HostHirIdentity,
) -> Result<NegotiatedTier, PassPlanError> {
    if caps.protocol_version != host.protocol_version {
        return Err(terminal_incompatible(
            requested_target,
            identity,
            format!("protocol_version={}", host.protocol_version),
            format!("protocol_version={}", caps.protocol_version),
            format!(
                "emitter protocol version {} is unsupported; host speaks {}",
                caps.protocol_version, host.protocol_version
            ),
            exit_status::CONFIG,
        ));
    }
    caps.check_target(canonical_target).map_err(|err| {
        terminal_incompatible(
            requested_target,
            identity,
            format!("target={canonical_target}"),
            format!("target={}", caps.target),
            err,
            exit_status::CONFIG,
        )
    })?;
    if caps.standalone_air {
        return Err(terminal_incompatible(
            requested_target,
            identity,
            "single-tier input_tiers=[hir] without standalone_air".to_owned(),
            format!(
                "standalone_air=true, input_tiers=[{}]",
                format_tier_list(&caps.input_tiers)
            ),
            format!(
                "terminal target `{requested_target}` requires standalone AIR and cannot consume HIR pass output"
            ),
            exit_status::UNAVAILABLE,
        ));
    }
    if caps.input_tiers.len() != 1 || caps.input_tiers[0].tier != Tier::Hir {
        return Err(terminal_incompatible(
            requested_target,
            identity,
            "single-tier input_tiers=[hir]".to_owned(),
            format!("input_tiers=[{}]", format_tier_list(&caps.input_tiers)),
            format!("terminal target `{requested_target}` must accept HIR as its sole input tier"),
            exit_status::UNAVAILABLE,
        ));
    }
    if package && !caps.supports_package {
        return Err(terminal_incompatible(
            requested_target,
            identity,
            "supports_package=true".to_owned(),
            "supports_package=false".to_owned(),
            format!("terminal target `{requested_target}` does not support package mode"),
            exit_status::UNAVAILABLE,
        ));
    }
    caps.check_profiles().map_err(|err| {
        terminal_incompatible(
            requested_target,
            identity,
            "supported emitter profile".to_owned(),
            err.clone(),
            err,
            exit_status::CONFIG,
        )
    })?;
    caps.validate().map_err(|err| {
        terminal_incompatible(
            requested_target,
            identity,
            "valid single-HIR emitter capabilities".to_owned(),
            err.clone(),
            err,
            exit_status::CONFIG,
        )
    })?;
    if !Tier::Hir.preparation_available() {
        return Err(terminal_incompatible(
            requested_target,
            identity,
            "host HIR preparation enabled".to_owned(),
            "host HIR preparation unavailable".to_owned(),
            "external HIR tier preparation is unavailable in this build".to_owned(),
            exit_status::UNAVAILABLE,
        ));
    }

    let hir_request = &caps.input_tiers[0];
    let host_hir_support = HostTierSupport {
        legacy_schemas: vec![host.schema_version],
        canonical_formats: vec![HIR_CANONICAL_FORMAT],
    };
    let negotiated = caps
        .negotiate_tiers(package, |tier, pkg| {
            if tier == Tier::Hir {
                host_hir_support.clone()
            } else {
                HostTierSupport::current(tier, pkg)
            }
        })
        .map_err(|err| {
            terminal_incompatible(
                requested_target,
                identity,
                format!(
                    "hir canonical_format={HIR_CANONICAL_FORMAT} or legacy_schema={}",
                    host.schema_version
                ),
                format_tier_request(hir_request),
                err,
                exit_status::CONFIG,
            )
        })?;

    negotiated
        .into_iter()
        .find(|entry| entry.tier == Tier::Hir)
        .ok_or_else(|| {
            terminal_incompatible(
                requested_target,
                identity,
                "negotiated HIR wire contract".to_owned(),
                format_tier_request(hir_request),
                format!("terminal target `{requested_target}` failed to negotiate HIR tier"),
                exit_status::CONFIG,
            )
        })
}

fn terminal_incompatible(
    requested_target: &str,
    identity: &PassProviderIdentity,
    expected: String,
    actual: String,
    reason: String,
    status: i32,
) -> PassPlanError {
    PassPlanError {
        kind: PassPlanErrorKind::TerminalIncompatible,
        stage_index: None,
        requested_name: requested_target.to_owned(),
        provider: Some(identity.clone()),
        expected_contract: Some(expected),
        actual_contract: Some(actual),
        reason,
        stage_failure: None,
        status,
    }
}

fn format_tier_list(tiers: &[TierRequest]) -> String {
    tiers
        .iter()
        .map(|req| req.tier.spelling())
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_tier_request(req: &TierRequest) -> String {
    format!(
        "tier={}, legacy_schemas={:?}, formats={:?}",
        req.tier.spelling(),
        req.legacy_versions(),
        req.formats
    )
}

enum RawProbeFailure {
    SpawnFailed {
        reason: String,
    },
    Timeout {
        timeout: Duration,
    },
    OversizedOutput {
        limit_bytes: usize,
        observed_bytes: usize,
    },
    InvalidUtf8 {
        valid_up_to: usize,
    },
    StderrOrExit {
        status: i32,
        refusals: Vec<Refusal>,
        stderr_lines: Vec<String>,
        reason: String,
    },
}

impl RawProbeFailure {
    fn into_pass_probe_error(self, provider: PassProviderIdentity) -> PassProbeError {
        match self {
            Self::SpawnFailed { reason } => PassProbeError {
                provider,
                kind: PassProbeErrorKind::SpawnFailed,
                expected_contract: Some("executable pass binary or linked provider".to_owned()),
                actual_contract: Some(reason.clone()),
                reason,
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::UNAVAILABLE,
                descriptor_error: None,
            },
            Self::Timeout { timeout } => PassProbeError {
                provider,
                kind: PassProbeErrorKind::Timeout,
                expected_contract: Some(format!(
                    "capabilities response within {}ms",
                    timeout.as_millis()
                )),
                actual_contract: Some(format!("timed out after {}ms", timeout.as_millis())),
                reason: format!(
                    "`capabilities` probe timed out after {}ms",
                    timeout.as_millis()
                ),
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::UNAVAILABLE,
                descriptor_error: None,
            },
            Self::OversizedOutput {
                limit_bytes,
                observed_bytes,
            } => PassProbeError {
                provider,
                kind: PassProbeErrorKind::OversizedOutput,
                expected_contract: Some(format!("capabilities output <= {limit_bytes} bytes")),
                actual_contract: Some(format!("observed >= {observed_bytes} bytes")),
                reason: format!(
                    "`capabilities` output exceeded {limit_bytes} byte ceiling (observed >= {observed_bytes} bytes)"
                ),
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::CONFIG,
                descriptor_error: None,
            },
            Self::InvalidUtf8 { valid_up_to } => PassProbeError {
                provider,
                kind: PassProbeErrorKind::InvalidUtf8,
                expected_contract: Some("valid UTF-8 JSON capabilities descriptor".to_owned()),
                actual_contract: Some(format!("invalid UTF-8 at byte offset {valid_up_to}")),
                reason: format!(
                    "`capabilities` output is not valid UTF-8 (invalid byte at offset {valid_up_to})"
                ),
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::CONFIG,
                descriptor_error: None,
            },
            Self::StderrOrExit {
                status,
                refusals,
                stderr_lines,
                reason,
            } => {
                let kind = if refusals.is_empty() {
                    PassProbeErrorKind::ExecutionFailed
                } else {
                    PassProbeErrorKind::Refusal
                };
                let actual_contract = if let Some(first) = refusals.first() {
                    Some(format!("refusal [{}]: {}", first.category, first.message))
                } else {
                    Some(reason.clone())
                };
                PassProbeError {
                    provider,
                    kind,
                    expected_contract: Some(
                        "exit status 0 with valid capabilities JSON".to_owned(),
                    ),
                    actual_contract,
                    reason,
                    refusals,
                    stderr_lines,
                    status,
                    descriptor_error: None,
                }
            }
        }
    }

    fn into_terminal_plan_error(
        self,
        requested_target: &str,
        provider: PassProviderIdentity,
    ) -> PassPlanError {
        let probe_err = self.into_pass_probe_error(provider);
        PassPlanError {
            kind: PassPlanErrorKind::TerminalProbeFailed,
            stage_index: None,
            requested_name: requested_target.to_owned(),
            provider: Some(probe_err.provider),
            expected_contract: probe_err.expected_contract,
            actual_contract: probe_err.actual_contract,
            reason: probe_err.reason,
            stage_failure: None,
            status: probe_err.status,
        }
    }
}

fn probe_provider_capabilities_text(
    provider: &PassProviderIdentity,
    verb: &str,
    limits: ProbeLimits,
) -> Result<String, RawProbeFailure> {
    if provider.in_process
        || in_process_pass(&provider.path).is_some()
        || in_process_emitter(&provider.path).is_some()
    {
        return probe_in_process_capabilities(provider, limits);
    }
    probe_external_capabilities(provider, verb, limits)
}

fn probe_in_process_capabilities(
    provider: &PassProviderIdentity,
    limits: ProbeLimits,
) -> Result<String, RawProbeFailure> {
    let result = if let Some(pass) = in_process_pass(&provider.path) {
        pass.capabilities_json()
    } else if let Some(emitter) = in_process_emitter(&provider.path) {
        emitter.capabilities_json()
    } else {
        return Err(RawProbeFailure::SpawnFailed {
            reason: format!(
                "in-process provider `{}` at `{}` is not registered",
                provider.name,
                provider.path.display()
            ),
        });
    };

    match result {
        Ok(json) => {
            if json.len() > limits.max_capabilities_bytes {
                return Err(RawProbeFailure::OversizedOutput {
                    limit_bytes: limits.max_capabilities_bytes,
                    observed_bytes: json.len(),
                });
            }
            Ok(json)
        }
        Err(err) => {
            let status = plugin_exit_failure_status(Some(i32::from(err.status())));
            let stderr_bytes = err.to_stderr_bytes();
            let capped_len = stderr_bytes.len().min(limits.max_stderr_bytes);
            let stderr_text = String::from_utf8_lossy(&stderr_bytes[..capped_len]);
            let (refusals, stderr_lines) = parse_refusals(&stderr_text);
            let reason = format_stderr_failure_reason(
                &provider.path,
                PASS_CAPABILITIES_VERB,
                Some(i32::from(err.status())),
                status,
                &refusals,
                &stderr_lines,
                false,
            );
            Err(RawProbeFailure::StderrOrExit {
                status,
                refusals,
                stderr_lines,
                reason,
            })
        }
    }
}

struct BoundedRead {
    bytes: Vec<u8>,
    truncated: bool,
}

fn read_bounded<R: Read>(
    mut reader: R,
    max_bytes: usize,
    overflow_flag: Option<&Arc<AtomicBool>>,
) -> std::io::Result<BoundedRead> {
    let mut bytes = Vec::new();
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    reader.by_ref().take(limit).read_to_end(&mut bytes)?;
    let truncated = bytes.len() > max_bytes;
    if truncated && let Some(flag) = overflow_flag {
        flag.store(true, Ordering::Release);
    }
    Ok(BoundedRead { bytes, truncated })
}

fn probe_external_capabilities(
    provider: &PassProviderIdentity,
    verb: &str,
    limits: ProbeLimits,
) -> Result<String, RawProbeFailure> {
    let mut command = Command::new(&provider.path);
    command
        .arg(verb)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = command
        .spawn()
        .map_err(|err| RawProbeFailure::SpawnFailed {
            reason: format!("cannot run `{} {verb}`: {err}", provider.path.display()),
        })?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_overflow = Arc::new(AtomicBool::new(false));
    let stdout_overflow_reader = Arc::clone(&stdout_overflow);
    let max_stdout = limits.max_capabilities_bytes;
    let max_stderr = limits.max_stderr_bytes;

    let stdout_thread = std::thread::spawn(move || -> std::io::Result<BoundedRead> {
        match stdout_pipe {
            Some(pipe) => read_bounded(pipe, max_stdout, Some(&stdout_overflow_reader)),
            None => Ok(BoundedRead {
                bytes: Vec::new(),
                truncated: false,
            }),
        }
    });
    let stderr_thread = std::thread::spawn(move || -> std::io::Result<BoundedRead> {
        match stderr_pipe {
            Some(pipe) => read_bounded(pipe, max_stderr, None),
            None => Ok(BoundedRead {
                bytes: Vec::new(),
                truncated: false,
            }),
        }
    });

    let deadline = Instant::now().checked_add(limits.timeout);
    let mut pause = Duration::from_millis(1);
    let mut timed_out = false;
    let mut stdout_overflowed = false;

    let wait_result = loop {
        if stdout_overflow.load(Ordering::Acquire) {
            stdout_overflowed = true;
            drop(child.kill());
            break child.wait();
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => {
                if deadline.is_some_and(|limit| Instant::now() >= limit) {
                    timed_out = true;
                    drop(child.kill());
                    break child.wait();
                }
                std::thread::sleep(pause);
                pause = (pause * 2).min(Duration::from_millis(10));
            }
            Err(err) => break Err(err),
        }
    };

    let stdout_read = stdout_thread
        .join()
        .map_err(|_| RawProbeFailure::SpawnFailed {
            reason: "capabilities stdout reader thread panicked".to_owned(),
        })?
        .map_err(|err| RawProbeFailure::SpawnFailed {
            reason: format!("cannot read capabilities stdout: {err}"),
        })?;
    let mut stderr_read = stderr_thread
        .join()
        .map_err(|_| RawProbeFailure::SpawnFailed {
            reason: "capabilities stderr reader thread panicked".to_owned(),
        })?
        .map_err(|err| RawProbeFailure::SpawnFailed {
            reason: format!("cannot read capabilities stderr: {err}"),
        })?;

    if timed_out {
        return Err(RawProbeFailure::Timeout {
            timeout: limits.timeout,
        });
    }
    if stdout_overflowed || stdout_read.truncated {
        return Err(RawProbeFailure::OversizedOutput {
            limit_bytes: limits.max_capabilities_bytes,
            observed_bytes: stdout_read.bytes.len(),
        });
    }

    let exit_status = wait_result.map_err(|err| RawProbeFailure::SpawnFailed {
        reason: format!(
            "cannot wait for `{} {verb}`: {err}",
            provider.path.display()
        ),
    })?;

    if stderr_read.truncated {
        stderr_read.bytes.truncate(limits.max_stderr_bytes);
    }
    let stderr_text = String::from_utf8_lossy(&stderr_read.bytes);
    let (refusals, stderr_lines) = parse_refusals(&stderr_text);
    let malformed_refusal = has_malformed_refusal_json(&stderr_text);

    if !exit_status.success() || !refusals.is_empty() || malformed_refusal {
        let status = plugin_exit_failure_status(exit_status.code());
        let reason = format_stderr_failure_reason(
            &provider.path,
            verb,
            exit_status.code(),
            status,
            &refusals,
            &stderr_lines,
            malformed_refusal,
        );
        return Err(RawProbeFailure::StderrOrExit {
            status,
            refusals,
            stderr_lines,
            reason,
        });
    }

    String::from_utf8(stdout_read.bytes).map_err(|err| RawProbeFailure::InvalidUtf8 {
        valid_up_to: err.utf8_error().valid_up_to(),
    })
}

fn has_malformed_refusal_json(stderr: &str) -> bool {
    for line in stderr.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (refusals, _) = parse_refusals(trimmed);
        if !refusals.is_empty() {
            continue;
        }
        let malformed = serde_json::from_str::<serde_json::Value>(trimmed)
            .ok()
            .is_some_and(|value| match value.get("kind") {
                Some(kind) => match kind.as_str() {
                    Some(kind) => kind.is_empty() || matches!(kind, "refusal" | "target_refusal"),
                    None => value.get("category").is_some() && value.get("message").is_some(),
                },
                None => value.get("category").is_some() && value.get("message").is_some(),
            });
        if malformed {
            return true;
        }
    }
    false
}

fn format_stderr_failure_reason(
    path: &Path,
    verb: &str,
    exit_code: Option<i32>,
    mapped_status: i32,
    refusals: &[Refusal],
    stderr_lines: &[String],
    malformed_refusal: bool,
) -> String {
    if let Some(first) = refusals.first() {
        return format!(
            "`{} {verb}` refused: [{}] {}",
            path.display(),
            first.category,
            first.message
        );
    }
    if malformed_refusal {
        return format!(
            "`{} {verb}` emitted malformed refusal record",
            path.display()
        );
    }
    if let Some(first_line) = stderr_lines.first() {
        let code_text =
            exit_code.map_or_else(|| "signal".to_owned(), |code| format!("exit code {code}"));
        return format!(
            "`{} {verb}` failed ({code_text}): {first_line}",
            path.display()
        );
    }
    let code_text = exit_code.map_or_else(
        || format!("signal, status {mapped_status}"),
        |code| format!("exit code {code}"),
    );
    format!("`{} {verb}` failed ({code_text})", path.display())
}

#[cfg(test)]
#[path = "pass_plan_test.rs"]
mod tests;
