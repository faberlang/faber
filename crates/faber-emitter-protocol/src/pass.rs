//! External HIR pass plugin protocol (`role: "pass"`).
//!
//! Defines the capability descriptor schema, strict fail-closed validation against the
//! host HIR schema and 64-bit structural shape identity, unit `+++ sexp hir` framing
//! helpers, and structured stage failures (`PassStageFailure`) for HIR-to-HIR passes.
//!
//! Parsing performs zero process execution and leaves external emitter negotiation
//! completely unchanged.

use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;

use serde::Deserialize;
use serde::de::{self, MapAccess, SeqAccess, Visitor};

use crate::{Failure, HIR_SCHEMA, PROTOCOL_MAJOR, Refusal, Tier, exit_status, valid_name};

/// Required `role` value identifying an HIR transformation pass descriptor.
pub const PASS_ROLE: &str = "pass";

/// Subcommand verb queried for a pass's versioned JSON capability descriptor.
pub const PASS_CAPABILITIES_VERB: &str = "capabilities";

/// Subcommand verb invoked to execute an HIR-to-HIR transformation.
pub const PASS_TRANSFORM_VERB: &str = "transform";

/// Required section prefix for unit-stream HIR framing (`+++ sexp hir`).
pub const PASS_SECTION_MARKER: &str = "sexp hir";

const FORBIDDEN_TIER_LIST_KEYS: &[&str] = &[
    "input_tiers",
    "output_tiers",
    "tiers",
    "extra_tiers",
    "schema_versions",
];

const FORBIDDEN_EMITTER_KEYS: &[&str] = &[
    "target",
    "output_extension",
    "library_output_extension",
    "supports_build",
    "distinct_build_verb",
    "supports_run",
    "package_files_v1",
    "package_omit_local_providers",
    "package_compact_hir",
    "package_bfab_versions",
    "package_module_digests",
    "supports_emit_library",
    "supports_rational",
    "standalone_air",
    "host_float_widen",
    "mir_options",
    "kir_target",
    "cache_section",
    "test_emission",
];

/// Host HIR wire identity used to validate a pass's input and output contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostHirIdentity {
    /// Expected plugin protocol major (`PROTOCOL_MAJOR`).
    pub protocol_version: u32,
    /// Expected HIR schema version (`HIR_SCHEMA`).
    pub schema_version: u32,
    /// Expected 64-bit structural shape fingerprint (`radix_hir_fhir::wire_shape_hash()`).
    pub shape_hash: u64,
}

impl HostHirIdentity {
    /// Current host HIR identity derived from this compiler build.
    #[must_use]
    pub fn current() -> Self {
        Self {
            protocol_version: PROTOCOL_MAJOR,
            schema_version: HIR_SCHEMA,
            shape_hash: radix_hir_fhir::wire_shape_hash(),
        }
    }

    /// Exact canonical decimal string representation of `shape_hash`.
    #[must_use]
    pub fn shape_hash_decimal(&self) -> String {
        self.shape_hash.to_string()
    }
}

/// HIR wire contract declared for one direction (input or output) of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassHirContract {
    /// IR tier (`Tier::Hir`).
    pub tier: Tier,
    /// Sequential HIR schema version expected/produced by the pass.
    pub schema_version: u32,
    /// 64-bit structural shape fingerprint parsed from canonical decimal text.
    pub shape_hash: u64,
}

impl PassHirContract {
    /// Construct a contract matching the current host HIR schema and shape hash.
    #[must_use]
    pub fn current() -> Self {
        let host = HostHirIdentity::current();
        Self {
            tier: Tier::Hir,
            schema_version: host.schema_version,
            shape_hash: host.shape_hash,
        }
    }

    /// Exact canonical decimal string representation of `shape_hash`.
    #[must_use]
    pub fn shape_hash_decimal(&self) -> String {
        self.shape_hash.to_string()
    }

    fn contract_summary(&self) -> String {
        format!(
            "tier={}, schema={}, shape={}",
            self.tier.spelling(),
            self.schema_version,
            self.shape_hash
        )
    }
}

/// Identity of the pass provider selected for a pipeline stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassProviderIdentity {
    /// Canonical provider name.
    pub name: String,
    /// Discovered executable path or virtual `in-process://...` path.
    pub path: PathBuf,
    /// Whether the provider executes in-process rather than as a subprocess.
    pub in_process: bool,
}

impl PassProviderIdentity {
    /// Construct an identity for an external pass executable.
    #[must_use]
    pub fn external(name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
            in_process: false,
        }
    }

    /// Construct an identity for an in-process registered pass provider.
    #[must_use]
    pub fn in_process(name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
            in_process: true,
        }
    }
}

impl fmt::Display for PassProviderIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = if self.in_process {
            "in-process"
        } else {
            "external"
        };
        write!(f, "{} ({mode}: {})", self.name, self.path.display())
    }
}

/// Versioned JSON capability descriptor returned by `<pass> capabilities`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "RawPassCapabilities")]
pub struct PassCapabilities {
    /// Protocol major version (must equal `PROTOCOL_MAJOR`).
    pub protocol_version: u32,
    /// Role tag (must equal `"pass"`).
    pub role: String,
    /// Exact pass name (`valid_name`).
    pub name: String,
    /// Optional human-readable description.
    pub description: String,
    /// Explicit package-mode support (`EmitterPackage` v1 directory transport).
    pub supports_package: bool,
    /// Whether repeated runs on identical HIR input always produce identical HIR output.
    /// Defaults to `false` when omitted from JSON.
    pub deterministic: bool,
    /// Whether host caches may reuse this pass's output when `deterministic` also holds.
    /// Defaults to `false` when omitted from JSON.
    pub cacheable: bool,
    /// Input HIR contract.
    pub input: PassHirContract,
    /// Output HIR contract.
    pub output: PassHirContract,
}

impl PassCapabilities {
    /// Parse a pass capability descriptor from UTF-8 JSON text without executing any process.
    ///
    /// # Errors
    ///
    /// Returns [`PassDescriptorError`] if the JSON is malformed, contains duplicate keys,
    /// omits required fields, uses emitter-only or multi-tier keys, or violates pass role,
    /// protocol version, name syntax, tier, or decimal `shape_hash` invariants.
    pub fn parse_str(json: &str) -> Result<Self, PassDescriptorError> {
        Self::parse_slice(json.as_bytes())
    }

    /// Parse a pass capability descriptor from JSON bytes without executing any process.
    ///
    /// # Errors
    ///
    /// Returns [`PassDescriptorError`] if the JSON is malformed, contains duplicate keys,
    /// omits required fields, uses emitter-only or multi-tier keys, or violates pass role,
    /// protocol version, name syntax, tier, or decimal `shape_hash` invariants.
    pub fn parse_slice(json: &[u8]) -> Result<Self, PassDescriptorError> {
        parse_pass_capabilities(json)
    }

    /// Whether host caches may reuse outputs from this pass (`deterministic && cacheable`).
    #[must_use]
    pub fn is_cache_eligible(&self) -> bool {
        self.deterministic && self.cacheable
    }

    /// Validate this pass descriptor against the current host HIR identity and exact pass name.
    ///
    /// # Errors
    ///
    /// Returns [`PassContractMismatch`] if protocol version, role, exact pass name, HIR tier,
    /// schema version, or 64-bit structural shape hash diverges from `expected_name` or host.
    pub fn validate(&self, expected_name: &str) -> Result<(), PassContractMismatch> {
        self.validate_with_host(expected_name, HostHirIdentity::current())
    }

    /// Validate this pass descriptor against an explicit host identity and exact pass name.
    ///
    /// # Errors
    ///
    /// Returns [`PassContractMismatch`] if protocol version, role, exact pass name, HIR tier,
    /// schema version, or 64-bit structural shape hash diverges from `expected_name` or `host`.
    pub fn validate_with_host(
        &self,
        expected_name: &str,
        host: HostHirIdentity,
    ) -> Result<(), PassContractMismatch> {
        if self.protocol_version != host.protocol_version {
            return Err(PassContractMismatch {
                kind: PassContractMismatchKind::ProtocolVersionMismatch,
                expected: format!("protocol_version={}", host.protocol_version),
                actual: format!("protocol_version={}", self.protocol_version),
                message: format!(
                    "pass protocol version {} is unsupported; host speaks {}",
                    self.protocol_version, host.protocol_version
                ),
            });
        }
        if self.role != PASS_ROLE {
            return Err(PassContractMismatch {
                kind: PassContractMismatchKind::RoleMismatch,
                expected: format!("role={PASS_ROLE}"),
                actual: format!("role={}", self.role),
                message: format!(
                    "plugin role `{}` cannot execute as an HIR pass; expected `{PASS_ROLE}`",
                    self.role
                ),
            });
        }
        if !valid_name(&self.name) || self.name != expected_name {
            return Err(PassContractMismatch {
                kind: PassContractMismatchKind::PassNameMismatch,
                expected: format!("name={expected_name}"),
                actual: format!("name={}", self.name),
                message: format!(
                    "pass declares name `{}`, but requested pass is `{expected_name}`",
                    self.name
                ),
            });
        }
        validate_hir_endpoint("input", self.input, host)?;
        validate_hir_endpoint("output", self.output, host)?;
        Ok(())
    }

    /// Validate both host contract compatibility and whether the requested route (unit vs package)
    /// is supported.
    ///
    /// # Errors
    ///
    /// Returns [`PassContractMismatch`] if host contract validation fails or `package` is `true`
    /// while `self.supports_package` is `false`.
    pub fn validate_route(
        &self,
        expected_name: &str,
        package: bool,
        host: HostHirIdentity,
    ) -> Result<(), PassContractMismatch> {
        self.validate_with_host(expected_name, host)?;
        if package && !self.supports_package {
            return Err(PassContractMismatch {
                kind: PassContractMismatchKind::PackageUnsupported,
                expected: "supports_package=true".to_owned(),
                actual: "supports_package=false".to_owned(),
                message: format!("HIR pass `{}` does not support package mode", self.name),
            });
        }
        Ok(())
    }

    /// Validate this pass descriptor in the context of one pipeline stage, returning a
    /// structured [`PassStageFailure`] on mismatch.
    ///
    /// # Errors
    ///
    /// Returns [`PassStageFailure`] carrying stage index, requested pass name, provider
    /// identity, and expected-vs-actual contract details on any mismatch.
    #[allow(clippy::result_large_err)]
    pub fn validate_for_stage(
        &self,
        stage_index: usize,
        requested_pass: &str,
        provider: PassProviderIdentity,
        package: bool,
        host: HostHirIdentity,
    ) -> Result<(), PassStageFailure> {
        self.validate_route(requested_pass, package, host)
            .map_err(|mismatch| {
                PassStageFailure::from_contract_mismatch(
                    stage_index,
                    requested_pass,
                    provider,
                    mismatch,
                )
            })
    }
}

fn validate_hir_endpoint(
    direction: &str,
    contract: PassHirContract,
    host: HostHirIdentity,
) -> Result<(), PassContractMismatch> {
    let expected = format!(
        "{direction}: tier=hir, schema={}, shape={}",
        host.schema_version, host.shape_hash
    );
    let actual = format!("{direction}: {}", contract.contract_summary());
    if contract.tier != Tier::Hir {
        return Err(PassContractMismatch {
            kind: PassContractMismatchKind::UnsupportedTier,
            expected,
            actual,
            message: format!(
                "pass {direction} tier `{}` is unsupported; HIR passes accept only `hir`",
                contract.tier.spelling()
            ),
        });
    }
    if contract.schema_version != host.schema_version {
        return Err(PassContractMismatch {
            kind: PassContractMismatchKind::HirSchemaMismatch,
            expected,
            actual,
            message: format!(
                "pass {direction} HIR schema version {} does not match host schema version {}",
                contract.schema_version, host.schema_version
            ),
        });
    }
    if contract.shape_hash == 0 || contract.shape_hash != host.shape_hash {
        return Err(PassContractMismatch {
            kind: PassContractMismatchKind::HirShapeHashMismatch,
            expected,
            actual,
            message: format!(
                "pass {direction} HIR shape hash `{}` does not match host shape hash `{}`",
                contract.shape_hash, host.shape_hash
            ),
        });
    }
    Ok(())
}

/// Classification of JSON descriptor parsing failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassDescriptorErrorKind {
    /// Syntax error, wrong JSON value type, or trailing bytes.
    MalformedJson,
    /// Duplicate key in any JSON object.
    DuplicateKey,
    /// Required descriptor field missing.
    MissingRequiredField,
    /// `protocol_version` does not equal `PROTOCOL_MAJOR`.
    BadProtocolVersion,
    /// `role` is missing or not `"pass"`.
    RoleMismatch,
    /// Pass `name` violates `valid_name`.
    InvalidPassName,
    /// Extra or non-HIR tier advertised.
    ExtraOrUnsupportedTier,
    /// Emitter-only capability field present on a pass descriptor.
    EmitterFieldNotAllowed,
    /// `shape_hash` is not a canonical decimal string `u64`.
    InvalidShapeHash,
    /// Unexpected field inside `input` or `output` contract object.
    UnknownContractField,
}

/// Error returned when parsing a pass capability descriptor JSON payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassDescriptorError {
    /// Failure category.
    pub kind: PassDescriptorErrorKind,
    /// Diagnostic explanation.
    pub message: String,
    /// Expected contract/format description, when known.
    pub expected: Option<String>,
    /// Actual observed value, when known.
    pub actual: Option<String>,
}

impl PassDescriptorError {
    fn new(
        kind: PassDescriptorErrorKind,
        message: impl Into<String>,
        expected: Option<String>,
        actual: Option<String>,
    ) -> Self {
        Self {
            kind,
            message: message.into(),
            expected,
            actual,
        }
    }
}

impl fmt::Display for PassDescriptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}

impl std::error::Error for PassDescriptorError {}

/// Classification of pass contract mismatches against the host or stage request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassContractMismatchKind {
    /// Protocol major version differs from host `PROTOCOL_MAJOR`.
    ProtocolVersionMismatch,
    /// Descriptor role is not `"pass"`.
    RoleMismatch,
    /// Pass name does not match the exact requested pass name.
    PassNameMismatch,
    /// Input or output tier is not `hir`.
    UnsupportedTier,
    /// Input or output HIR schema version differs from host `HIR_SCHEMA`.
    HirSchemaMismatch,
    /// Input or output 64-bit structural shape hash differs from host `wire_shape_hash()`.
    HirShapeHashMismatch,
    /// Package execution was requested for a pass with `supports_package: false`.
    PackageUnsupported,
}

/// Detailed contract mismatch returned by [`PassCapabilities::validate_with_host`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassContractMismatch {
    /// Mismatch category.
    pub kind: PassContractMismatchKind,
    /// Expected contract summary.
    pub expected: String,
    /// Actual contract summary.
    pub actual: String,
    /// Human-readable mismatch explanation.
    pub message: String,
}

impl fmt::Display for PassContractMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}

impl std::error::Error for PassContractMismatch {}

/// Failure category for a single stage in an HIR pass pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassStageFailureKind {
    /// Descriptor JSON was malformed or violated pass descriptor rules.
    InvalidDescriptor,
    /// Descriptor parsed cleanly, but its contract did not match host/stage expectations.
    ContractMismatch,
    /// Provider wrote structured refusal record(s) to stderr.
    Refusal,
    /// Provider exited with failure without structured refusal records.
    ExecutionFailed,
    /// Pass output failed HIR framing or host validation before the next stage.
    InvalidOutput,
}

/// Structured failure record for a single stage in an HIR pass pipeline.
#[derive(Debug)]
pub struct PassStageFailure {
    /// Zero-based stage index in the pass pipeline.
    pub stage_index: usize,
    /// Exact pass name requested at this stage.
    pub requested_pass: String,
    /// Provider identity resolved for this stage.
    pub provider: PassProviderIdentity,
    /// Stage failure category.
    pub kind: PassStageFailureKind,
    /// Expected contract description, when applicable.
    pub expected_contract: Option<String>,
    /// Actual contract or observed descriptor/output summary, when applicable.
    pub actual_contract: Option<String>,
    /// Human-readable failure reason.
    pub reason: String,
    /// Structured refusal records parsed from provider stderr.
    pub refusals: Vec<Refusal>,
    /// Verbatim non-refusal stderr lines emitted by the provider.
    pub stderr_lines: Vec<String>,
    /// Protocol `sysexits.h`-style exit status class (`exit_status::*`).
    pub status: i32,
}

impl PassStageFailure {
    /// Construct a stage failure from a descriptor parsing error.
    #[must_use]
    pub fn from_descriptor_error(
        stage_index: usize,
        requested_pass: impl Into<String>,
        provider: PassProviderIdentity,
        error: PassDescriptorError,
    ) -> Self {
        Self {
            stage_index,
            requested_pass: requested_pass.into(),
            provider,
            kind: PassStageFailureKind::InvalidDescriptor,
            expected_contract: error.expected,
            actual_contract: error.actual,
            reason: error.message,
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            status: exit_status::CONFIG,
        }
    }

    /// Construct a stage failure from a host/route contract mismatch.
    #[must_use]
    pub fn from_contract_mismatch(
        stage_index: usize,
        requested_pass: impl Into<String>,
        provider: PassProviderIdentity,
        mismatch: PassContractMismatch,
    ) -> Self {
        let status = match mismatch.kind {
            PassContractMismatchKind::PackageUnsupported => exit_status::UNAVAILABLE,
            PassContractMismatchKind::ProtocolVersionMismatch
            | PassContractMismatchKind::RoleMismatch
            | PassContractMismatchKind::PassNameMismatch
            | PassContractMismatchKind::UnsupportedTier
            | PassContractMismatchKind::HirSchemaMismatch
            | PassContractMismatchKind::HirShapeHashMismatch => exit_status::CONFIG,
        };
        Self {
            stage_index,
            requested_pass: requested_pass.into(),
            provider,
            kind: PassStageFailureKind::ContractMismatch,
            expected_contract: Some(mismatch.expected),
            actual_contract: Some(mismatch.actual),
            reason: mismatch.message,
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            status,
        }
    }

    /// Construct a stage failure from a failing provider exit code and stderr payload,
    /// reusing [`crate::parse_refusals`] and [`crate::plugin_exit_failure_status`].
    #[must_use]
    pub fn from_stderr(
        stage_index: usize,
        requested_pass: impl Into<String>,
        provider: PassProviderIdentity,
        exit_code: Option<i32>,
        stderr: &str,
    ) -> Self {
        let requested_pass = requested_pass.into();
        let (refusals, stderr_lines) = crate::parse_refusals(stderr);
        let status = crate::plugin_exit_failure_status(exit_code);
        let (kind, reason) = if let Some(first) = refusals.first() {
            (
                PassStageFailureKind::Refusal,
                format!(
                    "pass stage {stage_index} (`{requested_pass}`) refused by `{}`: [{}] {}",
                    provider.name, first.category, first.message
                ),
            )
        } else if let Some(first_line) = stderr_lines.first() {
            (
                PassStageFailureKind::ExecutionFailed,
                format!(
                    "pass stage {stage_index} (`{requested_pass}`) failed in `{}`: {first_line}",
                    provider.name
                ),
            )
        } else {
            (
                PassStageFailureKind::ExecutionFailed,
                format!(
                    "pass stage {stage_index} (`{requested_pass}`) failed in `{}` (exit status {status})",
                    provider.name
                ),
            )
        };
        Self {
            stage_index,
            requested_pass,
            provider,
            kind,
            expected_contract: None,
            actual_contract: None,
            reason,
            refusals,
            stderr_lines,
            status,
        }
    }

    /// Construct a stage failure when pass output fails host framing or HIR validation.
    #[must_use]
    pub fn invalid_output(
        stage_index: usize,
        requested_pass: impl Into<String>,
        provider: PassProviderIdentity,
        expected_contract: impl Into<String>,
        actual_contract: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            stage_index,
            requested_pass: requested_pass.into(),
            provider,
            kind: PassStageFailureKind::InvalidOutput,
            expected_contract: Some(expected_contract.into()),
            actual_contract: Some(actual_contract.into()),
            reason: reason.into(),
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            status: exit_status::DATA_ERROR,
        }
    }

    /// Convert this stage failure into the shared protocol [`Failure`].
    #[must_use]
    pub fn to_failure(&self) -> Failure {
        if let Some(first) = self.refusals.first() {
            return Failure::refusal(self.status, first);
        }
        Failure::new(self.status, self.to_string())
    }
}

impl fmt::Display for PassStageFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "pass stage {} (`{}` via {}): {}",
            self.stage_index, self.requested_pass, self.provider, self.reason
        )?;
        if let (Some(expected), Some(actual)) = (&self.expected_contract, &self.actual_contract) {
            write!(f, " (expected {expected}, got {actual})")?;
        }
        Ok(())
    }
}

impl std::error::Error for PassStageFailure {}

/// Parse a capability descriptor JSON payload and validate it for a pipeline stage without
/// spawning any subprocess.
///
/// # Errors
///
/// Returns [`PassStageFailure`] when parsing fails (`InvalidDescriptor`) or when the parsed
/// descriptor mismatches the requested pass name, route, or host HIR identity (`ContractMismatch`).
#[allow(clippy::result_large_err)]
pub fn negotiate_pass_stage(
    stage_index: usize,
    requested_pass: &str,
    provider: PassProviderIdentity,
    capabilities_json: &[u8],
    package: bool,
    host: HostHirIdentity,
) -> Result<PassCapabilities, PassStageFailure> {
    let caps = PassCapabilities::parse_slice(capabilities_json).map_err(|err| {
        PassStageFailure::from_descriptor_error(stage_index, requested_pass, provider.clone(), err)
    })?;
    caps.validate_for_stage(stage_index, requested_pass, provider, package, host)?;
    Ok(caps)
}

/// Validate that a unit-stream `.fab` document carries exactly one `+++ sexp hir` section
/// and no non-HIR tier sections (`mir`, `air`, `lir`, `kir`).
///
/// Returns `(optional_toml_header, hir_section_body)`.
///
/// # Errors
///
/// Returns a descriptive error string if the document omits `+++ sexp hir`, contains duplicate
/// `+++ sexp hir` sections, carries another tier section, or has an empty HIR body.
pub fn validate_hir_unit_document(document: &str) -> Result<(Option<String>, String), String> {
    let (header, sections) = crate::split_document(document);
    let mut hir_body: Option<String> = None;
    for (marker, body) in sections {
        if marker == PASS_SECTION_MARKER
            || marker
                .strip_prefix(PASS_SECTION_MARKER)
                .is_some_and(|rest| rest.starts_with(' '))
        {
            if hir_body.is_some() {
                return Err("HIR pass document has duplicate `+++ sexp hir` sections".to_owned());
            }
            if body.trim().is_empty() {
                return Err("HIR pass document has an empty `+++ sexp hir` section".to_owned());
            }
            hir_body = Some(body);
        } else if marker == "sexp" || marker.starts_with("sexp ") {
            return Err(format!(
                "HIR pass document contains unsupported section `+++ {marker}`; expected only `+++ sexp hir`"
            ));
        }
    }
    let body = hir_body
        .ok_or_else(|| "HIR pass document is missing required `+++ sexp hir` section".to_owned())?;
    Ok((header, body))
}

/// Parse a pass capability descriptor from raw JSON bytes without executing any process.
///
/// # Errors
///
/// Returns [`PassDescriptorError`] on malformed JSON, duplicate keys, missing required fields,
/// or any violated pass protocol invariant.
pub fn parse_pass_capabilities(json: &[u8]) -> Result<PassCapabilities, PassDescriptorError> {
    let mut deserializer = serde_json::Deserializer::from_slice(json);
    let raw = RawPassCapabilities::deserialize(&mut deserializer)
        .map_err(|err| classify_serde_descriptor_error(&err))?;
    deserializer
        .end()
        .map_err(|err| classify_serde_descriptor_error(&err))?;
    PassCapabilities::try_from_raw(raw)
}

const ERR_TAG_DUPLICATE_KEY: &str = "pass_dup_key:";
const ERR_TAG_FORBIDDEN_TIER_KEY: &str = "pass_forbidden_tier:";
const ERR_TAG_FORBIDDEN_EMITTER_KEY: &str = "pass_forbidden_emitter:";
const ERR_TAG_MISSING_FIELD: &str = "pass_missing_field:";
const ERR_TAG_ROLE_MISSING: &str = "pass_missing_role:";
const ERR_TAG_SHAPE_TYPE: &str = "pass_shape_type:";
const ERR_TAG_UNKNOWN_CONTRACT_FIELD: &str = "pass_unknown_contract:";

fn classify_serde_descriptor_error(err: &serde_json::Error) -> PassDescriptorError {
    let text = err.to_string();
    if let Some(detail) = text.strip_prefix(ERR_TAG_DUPLICATE_KEY) {
        return PassDescriptorError::new(
            PassDescriptorErrorKind::DuplicateKey,
            detail.to_owned(),
            Some("unique JSON object keys".to_owned()),
            Some(detail.to_owned()),
        );
    }
    if let Some(detail) = text.strip_prefix(ERR_TAG_FORBIDDEN_TIER_KEY) {
        return PassDescriptorError::new(
            PassDescriptorErrorKind::ExtraOrUnsupportedTier,
            detail.to_owned(),
            Some("single `input` and `output` HIR contracts".to_owned()),
            Some(detail.to_owned()),
        );
    }
    if let Some(detail) = text.strip_prefix(ERR_TAG_FORBIDDEN_EMITTER_KEY) {
        return PassDescriptorError::new(
            PassDescriptorErrorKind::EmitterFieldNotAllowed,
            detail.to_owned(),
            Some("pass-only capability descriptor".to_owned()),
            Some(detail.to_owned()),
        );
    }
    if let Some(detail) = text.strip_prefix(ERR_TAG_ROLE_MISSING) {
        return PassDescriptorError::new(
            PassDescriptorErrorKind::RoleMismatch,
            detail.to_owned(),
            Some(format!("role={PASS_ROLE}")),
            Some("missing role".to_owned()),
        );
    }
    if let Some(detail) = text.strip_prefix(ERR_TAG_MISSING_FIELD) {
        return PassDescriptorError::new(
            PassDescriptorErrorKind::MissingRequiredField,
            detail.to_owned(),
            None,
            None,
        );
    }
    if let Some(detail) = text.strip_prefix(ERR_TAG_SHAPE_TYPE) {
        return PassDescriptorError::new(
            PassDescriptorErrorKind::InvalidShapeHash,
            detail.to_owned(),
            Some("decimal u64 string".to_owned()),
            Some(detail.to_owned()),
        );
    }
    if let Some(detail) = text.strip_prefix(ERR_TAG_UNKNOWN_CONTRACT_FIELD) {
        return PassDescriptorError::new(
            PassDescriptorErrorKind::UnknownContractField,
            detail.to_owned(),
            Some("only tier, schema_version, shape_hash".to_owned()),
            Some(detail.to_owned()),
        );
    }
    PassDescriptorError::new(
        PassDescriptorErrorKind::MalformedJson,
        format!("invalid pass capabilities JSON: {text}"),
        None,
        None,
    )
}

/// Validates arbitrary JSON values (such as unknown advisory fields) to ensure no object
/// contains duplicate keys anywhere in its subtree.
struct UniqueJsonCheck;

impl<'de> Deserialize<'de> for UniqueJsonCheck {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct UniqueVisitor;

        impl<'de> Visitor<'de> for UniqueVisitor {
            type Value = UniqueJsonCheck;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any valid JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
                Ok(UniqueJsonCheck)
            }

            fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
                Ok(UniqueJsonCheck)
            }

            fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
                Ok(UniqueJsonCheck)
            }

            fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
                Ok(UniqueJsonCheck)
            }

            fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
                Ok(UniqueJsonCheck)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(UniqueJsonCheck)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(UniqueJsonCheck)
            }

            fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                UniqueJsonCheck::deserialize(deserializer)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<UniqueJsonCheck>()?.is_some() {}
                Ok(UniqueJsonCheck)
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut seen = BTreeSet::new();
                while let Some((key, _)) = map.next_entry::<String, UniqueJsonCheck>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "{ERR_TAG_DUPLICATE_KEY}duplicate JSON key `{key}`"
                        )));
                    }
                }
                Ok(UniqueJsonCheck)
            }
        }

        deserializer.deserialize_any(UniqueVisitor)
    }
}

/// Strictly requires a JSON string for `shape_hash` (never accepts JSON numbers/floats).
struct RawShapeHash(String);

impl<'de> Deserialize<'de> for RawShapeHash {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ShapeHashVisitor;

        impl Visitor<'_> for ShapeHashVisitor {
            type Value = RawShapeHash;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a canonical decimal u64 string")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(RawShapeHash(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(RawShapeHash(v))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Err(de::Error::custom(format!(
                    "{ERR_TAG_SHAPE_TYPE}`shape_hash` must be a decimal string, got integer `{v}`"
                )))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Err(de::Error::custom(format!(
                    "{ERR_TAG_SHAPE_TYPE}`shape_hash` must be a decimal string, got integer `{v}`"
                )))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Err(de::Error::custom(format!(
                    "{ERR_TAG_SHAPE_TYPE}`shape_hash` must be a decimal string, got float `{v}`"
                )))
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Err(de::Error::custom(format!(
                    "{ERR_TAG_SHAPE_TYPE}`shape_hash` must be a decimal string, got boolean `{v}`"
                )))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Err(de::Error::custom(format!(
                    "{ERR_TAG_SHAPE_TYPE}`shape_hash` must be a decimal string, got null"
                )))
            }
        }

        deserializer.deserialize_any(ShapeHashVisitor)
    }
}

struct RawHirContract {
    tier: String,
    schema_version: u32,
    shape_hash: String,
}

impl<'de> Deserialize<'de> for RawHirContract {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ContractVisitor;

        impl<'de> Visitor<'de> for ContractVisitor {
            type Value = RawHirContract;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an HIR pass contract object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut seen = BTreeSet::new();
                let mut tier: Option<String> = None;
                let mut schema_version: Option<u32> = None;
                let mut shape_hash: Option<RawShapeHash> = None;

                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "{ERR_TAG_DUPLICATE_KEY}duplicate JSON key `{key}` in contract object"
                        )));
                    }
                    match key.as_str() {
                        "tier" => tier = Some(map.next_value()?),
                        "schema_version" => schema_version = Some(map.next_value()?),
                        "shape_hash" => shape_hash = Some(map.next_value()?),
                        other => {
                            return Err(de::Error::custom(format!(
                                "{ERR_TAG_UNKNOWN_CONTRACT_FIELD}unexpected field `{other}` in pass HIR contract"
                            )));
                        }
                    }
                }

                let tier = tier.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `tier` field in pass contract"
                    ))
                })?;
                let schema_version = schema_version.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `schema_version` field in pass contract"
                    ))
                })?;
                let shape_hash = shape_hash.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `shape_hash` field in pass contract"
                    ))
                })?;

                Ok(RawHirContract {
                    tier,
                    schema_version,
                    shape_hash: shape_hash.0,
                })
            }
        }

        deserializer.deserialize_map(ContractVisitor)
    }
}

struct RawPassCapabilities {
    protocol_version: u32,
    role: String,
    name: String,
    description: String,
    supports_package: bool,
    deterministic: bool,
    cacheable: bool,
    input: RawHirContract,
    output: RawHirContract,
}

impl<'de> Deserialize<'de> for RawPassCapabilities {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct PassCapabilitiesVisitor;

        impl<'de> Visitor<'de> for PassCapabilitiesVisitor {
            type Value = RawPassCapabilities;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an HIR pass capability descriptor object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut seen = BTreeSet::new();
                let mut protocol_version: Option<u32> = None;
                let mut role: Option<String> = None;
                let mut name: Option<String> = None;
                let mut description: Option<String> = None;
                let mut supports_package: Option<bool> = None;
                let mut deterministic: Option<bool> = None;
                let mut cacheable: Option<bool> = None;
                let mut input: Option<RawHirContract> = None;
                let mut output: Option<RawHirContract> = None;

                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "{ERR_TAG_DUPLICATE_KEY}duplicate JSON key `{key}` in pass descriptor"
                        )));
                    }
                    if FORBIDDEN_TIER_LIST_KEYS.contains(&key.as_str()) {
                        return Err(de::Error::custom(format!(
                            "{ERR_TAG_FORBIDDEN_TIER_KEY}field `{key}` is forbidden on HIR pass descriptors; declare `input` and `output` HIR contracts only"
                        )));
                    }
                    if FORBIDDEN_EMITTER_KEYS.contains(&key.as_str()) {
                        return Err(de::Error::custom(format!(
                            "{ERR_TAG_FORBIDDEN_EMITTER_KEY}emitter capability field `{key}` is forbidden on HIR pass descriptors"
                        )));
                    }
                    match key.as_str() {
                        "protocol_version" => protocol_version = Some(map.next_value()?),
                        "role" => role = Some(map.next_value()?),
                        "name" => name = Some(map.next_value()?),
                        "description" => description = Some(map.next_value()?),
                        "supports_package" => supports_package = Some(map.next_value()?),
                        "deterministic" => deterministic = Some(map.next_value()?),
                        "cacheable" => cacheable = Some(map.next_value()?),
                        "input" => input = Some(map.next_value()?),
                        "output" => output = Some(map.next_value()?),
                        _ => {
                            let _: UniqueJsonCheck = map.next_value()?;
                        }
                    }
                }

                let role = role.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_ROLE_MISSING}missing required `role` field; expected `{PASS_ROLE}`"
                    ))
                })?;
                let protocol_version = protocol_version.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `protocol_version` field"
                    ))
                })?;
                let name = name.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `name` field"
                    ))
                })?;
                let supports_package = supports_package.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `supports_package` field"
                    ))
                })?;
                let input = input.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `input` HIR contract"
                    ))
                })?;
                let output = output.ok_or_else(|| {
                    de::Error::custom(format!(
                        "{ERR_TAG_MISSING_FIELD}missing required `output` HIR contract"
                    ))
                })?;

                Ok(RawPassCapabilities {
                    protocol_version,
                    role,
                    name,
                    description: description.unwrap_or_default(),
                    supports_package,
                    deterministic: deterministic.unwrap_or(false),
                    cacheable: cacheable.unwrap_or(false),
                    input,
                    output,
                })
            }
        }

        deserializer.deserialize_map(PassCapabilitiesVisitor)
    }
}

impl PassCapabilities {
    fn try_from_raw(raw: RawPassCapabilities) -> Result<Self, PassDescriptorError> {
        if raw.role != PASS_ROLE {
            return Err(PassDescriptorError::new(
                PassDescriptorErrorKind::RoleMismatch,
                format!(
                    "descriptor role `{}` is not `{PASS_ROLE}`; emitters cannot be accepted as HIR passes",
                    raw.role
                ),
                Some(format!("role={PASS_ROLE}")),
                Some(format!("role={}", raw.role)),
            ));
        }
        if raw.protocol_version != PROTOCOL_MAJOR {
            return Err(PassDescriptorError::new(
                PassDescriptorErrorKind::BadProtocolVersion,
                format!(
                    "pass protocol version {} is unsupported; this faber speaks {PROTOCOL_MAJOR}",
                    raw.protocol_version
                ),
                Some(format!("protocol_version={PROTOCOL_MAJOR}")),
                Some(format!("protocol_version={}", raw.protocol_version)),
            ));
        }
        if !valid_name(&raw.name) {
            return Err(PassDescriptorError::new(
                PassDescriptorErrorKind::InvalidPassName,
                format!("invalid pass name `{}`", raw.name),
                Some("valid ASCII pass name ([A-Za-z0-9_-]+)".to_owned()),
                Some(raw.name),
            ));
        }
        let input = parse_raw_hir_contract("input", &raw.input)?;
        let output = parse_raw_hir_contract("output", &raw.output)?;

        Ok(Self {
            protocol_version: raw.protocol_version,
            role: raw.role,
            name: raw.name,
            description: raw.description,
            supports_package: raw.supports_package,
            deterministic: raw.deterministic,
            cacheable: raw.cacheable,
            input,
            output,
        })
    }
}

impl TryFrom<RawPassCapabilities> for PassCapabilities {
    type Error = PassDescriptorError;

    fn try_from(raw: RawPassCapabilities) -> Result<Self, Self::Error> {
        Self::try_from_raw(raw)
    }
}

fn parse_raw_hir_contract(
    direction: &str,
    raw: &RawHirContract,
) -> Result<PassHirContract, PassDescriptorError> {
    let tier = Tier::parse(&raw.tier).ok_or_else(|| {
        PassDescriptorError::new(
            PassDescriptorErrorKind::ExtraOrUnsupportedTier,
            format!("unknown {direction} tier `{}`; expected `hir`", raw.tier),
            Some("tier=hir".to_owned()),
            Some(format!("tier={}", raw.tier)),
        )
    })?;
    if tier != Tier::Hir {
        return Err(PassDescriptorError::new(
            PassDescriptorErrorKind::ExtraOrUnsupportedTier,
            format!(
                "unsupported {direction} tier `{}`; HIR passes accept only `hir`",
                tier.spelling()
            ),
            Some("tier=hir".to_owned()),
            Some(format!("tier={}", tier.spelling())),
        ));
    }
    let shape_hash = parse_canonical_decimal_u64(direction, &raw.shape_hash)?;
    Ok(PassHirContract {
        tier,
        schema_version: raw.schema_version,
        shape_hash,
    })
}

fn parse_canonical_decimal_u64(direction: &str, raw: &str) -> Result<u64, PassDescriptorError> {
    if raw.is_empty()
        || !raw.bytes().all(|byte| byte.is_ascii_digit())
        || (raw != "0" && raw.starts_with('0'))
    {
        return Err(PassDescriptorError::new(
            PassDescriptorErrorKind::InvalidShapeHash,
            format!(
                "invalid {direction} `shape_hash` `{raw}`; expected canonical unsigned decimal u64 string"
            ),
            Some("canonical decimal u64 string".to_owned()),
            Some(raw.to_owned()),
        ));
    }
    raw.parse::<u64>().map_err(|err| {
        PassDescriptorError::new(
            PassDescriptorErrorKind::InvalidShapeHash,
            format!("invalid {direction} `shape_hash` `{raw}`: {err}"),
            Some("canonical decimal u64 string".to_owned()),
            Some(raw.to_owned()),
        )
    })
}

#[cfg(test)]
#[path = "pass_test.rs"]
mod tests;
