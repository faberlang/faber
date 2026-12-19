//! Effective policy and non-source input fingerprinting for the local IR cache.
//!
//! Freshness stamps over authored source text and imported interface digests alone cannot capture
//! compiler build identity, resolved reader locale rows, frontmatter/edition overrides, diagnostic
//! and lint modes, command/test modes, embedded asset bytes, target knobs, or tier lowering
//! switches. This module defines a versioned, deterministic [`EffectivePolicyFingerprint`] record
//! and canonical SHA-256 digest over every non-source input family that can alter analysis,
//! admission, or generated IR.
//!
//! Reuse is strictly **fail-closed**: an unknown/empty producer build identity, a missing
//! required input field, an unsupported schema version, an invalid digest/path, or any observed
//! undeclared/untracked read explicitly disables reuse via [`ReuseEligibility::Disabled`] and
//! [`PolicyFingerprintError::ReuseDisabled`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use super::digest::{hash_digest_map, hash_str_map};
use super::{
    Sha256Hex, StoreContractError, TierProfile, hash_len_prefixed_str, normalize_source_path,
    validate_normalized_source_path,
};

/// Schema version of the effective policy fingerprint contract.
pub const POLICY_FINGERPRINT_SCHEMA_VERSION: u32 = 1;

const POLICY_FINGERPRINT_DOMAIN_V1: &[u8] = b"faber.ir-cache.policy-fingerprint.v1\0";

const REQUIRED_TOP_LEVEL_FIELDS: [&str; 9] = [
    "schema_version",
    "producer",
    "reader",
    "source",
    "mode",
    "embedded_inputs",
    "tier_lowering",
    "target",
    "untracked_inputs_observed",
];

/// Explicit reason why cache reuse is disabled for an [`EffectivePolicyFingerprint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum PolicyDisableReason {
    /// Producer build identity was absent, empty, whitespace-only, or explicitly `"unknown"`.
    UnknownProducerBuildIdentity,
    /// An undeclared or untracked input read was observed while preparing or compiling the unit.
    UntrackedInputsObserved {
        /// Optional diagnostic detail describing the untracked input read.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// A required fingerprint field was missing or empty.
    MissingRequiredField {
        /// Dotted field path of the missing input.
        field: String,
    },
    /// Fingerprint record declared an unsupported schema version.
    UnsupportedSchemaVersion {
        /// Schema version found in the record.
        found: u32,
        /// Schema version expected by this reader ([`POLICY_FINGERPRINT_SCHEMA_VERSION`]).
        expected: u32,
    },
    /// A field failed format or structural validation.
    InvalidField {
        /// Dotted field path of the invalid input.
        field: String,
        /// Human-readable reason validation rejected the field.
        detail: String,
    },
}

impl fmt::Display for PolicyDisableReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownProducerBuildIdentity => {
                f.write_str("producer build identity is unknown or empty")
            }
            Self::UntrackedInputsObserved {
                detail: Some(detail),
            } => {
                write!(f, "untracked inputs observed: {detail}")
            }
            Self::UntrackedInputsObserved { detail: None } => {
                f.write_str("untracked inputs observed")
            }
            Self::MissingRequiredField { field } => {
                write!(f, "missing required policy fingerprint field `{field}`")
            }
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported policy fingerprint schema version {found} (expected {expected})"
            ),
            Self::InvalidField { field, detail } => {
                write!(f, "invalid policy fingerprint field `{field}`: {detail}")
            }
        }
    }
}

/// Fail-closed reuse verdict derived from an [`EffectivePolicyFingerprint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "value", rename_all = "snake_case")]
pub enum ReuseEligibility {
    /// All required policy inputs are known and validated; reuse is allowed under this digest.
    Enabled(Sha256Hex),
    /// Reuse is strictly disabled for the stated reason.
    Disabled(PolicyDisableReason),
}

impl ReuseEligibility {
    /// Whether cache reuse is enabled under a validated fingerprint digest.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        matches!(self, Self::Enabled(_))
    }

    /// Return the canonical fingerprint digest when reuse is enabled.
    #[must_use]
    pub const fn digest(&self) -> Option<&Sha256Hex> {
        match self {
            Self::Enabled(digest) => Some(digest),
            Self::Disabled(_) => None,
        }
    }

    /// Return the disabling reason when reuse is disabled.
    #[must_use]
    pub const fn disable_reason(&self) -> Option<&PolicyDisableReason> {
        match self {
            Self::Enabled(_) => None,
            Self::Disabled(reason) => Some(reason),
        }
    }
}

/// Typed errors returned when validating, encoding, decoding, or hashing a policy fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyFingerprintError {
    /// Record schema version does not match [`POLICY_FINGERPRINT_SCHEMA_VERSION`].
    UnsupportedSchemaVersion {
        /// Schema version found in the input.
        found: u32,
        /// Schema version expected by this reader.
        expected: u32,
    },
    /// Fail-closed refusal preventing cache reuse.
    ReuseDisabled(PolicyDisableReason),
    /// A digest field was not 64 lowercase hexadecimal ASCII characters.
    InvalidDigest {
        /// Field name carrying the invalid digest.
        field: &'static str,
        /// Rejected digest text.
        found: String,
    },
    /// A field contained invalid characters or violated structural invariants.
    InvalidField {
        /// Field name carrying the invalid value.
        field: &'static str,
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// An embedded input path was not in strict normalized forward-slash relative form.
    UnnormalizedEmbedPath {
        /// Rejected embed path text.
        path: String,
    },
    /// Canonical JSON encoding or decoding failed.
    InvalidEncoding {
        /// Human-readable codec failure reason.
        detail: String,
    },
    /// Encoding a resolved reader locale pack image failed.
    ReaderPackEncodeFailed {
        /// Human-readable serialization failure reason.
        detail: String,
    },
    /// Underlying store-contract validation error (for example from [`TierProfile`]).
    Contract(StoreContractError),
}

impl fmt::Display for PolicyFingerprintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported policy fingerprint schema version {found} (expected {expected})"
            ),
            Self::ReuseDisabled(reason) => write!(f, "cache reuse disabled: {reason}"),
            Self::InvalidDigest { field, found } => {
                write!(f, "invalid SHA-256 hex digest in `{field}`: `{found}`")
            }
            Self::InvalidField { field, detail } => {
                write!(f, "invalid policy fingerprint field `{field}`: {detail}")
            }
            Self::UnnormalizedEmbedPath { path } => {
                write!(f, "unnormalized embedded input path `{path}`")
            }
            Self::InvalidEncoding { detail } => {
                write!(f, "invalid policy fingerprint canonical encoding: {detail}")
            }
            Self::ReaderPackEncodeFailed { detail } => {
                write!(f, "failed to encode reader locale pack image: {detail}")
            }
            Self::Contract(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PolicyFingerprintError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contract(error) => Some(error),
            _ => None,
        }
    }
}

impl From<StoreContractError> for PolicyFingerprintError {
    fn from(error: StoreContractError) -> Self {
        match error {
            StoreContractError::InvalidDigest { field, found } => {
                Self::InvalidDigest { field, found }
            }
            other => Self::Contract(other),
        }
    }
}

/// Compiler producer identity and compiled feature set participating in derivation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerIdentity {
    /// Declared compiler version string (for example `"1.34.0"`).
    pub compiler_version: String,
    /// Concrete build identity (for example commit hash or build digest).
    ///
    /// `None`, empty, whitespace-only, or case-insensitive `"unknown"` explicitly disables reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_identity: Option<String>,
    /// Sorted set of compiled compiler/Cargo feature flags affecting behavior or IR.
    pub features: BTreeSet<String>,
}

impl ProducerIdentity {
    /// Return `true` when `build_identity` is present and represents a known build.
    #[must_use]
    pub fn has_known_build_identity(&self) -> bool {
        self.build_identity
            .as_deref()
            .is_some_and(is_known_build_identity)
    }

    fn check_reuse(&self) -> Result<(), PolicyDisableReason> {
        if !self.has_known_build_identity() {
            return Err(PolicyDisableReason::UnknownProducerBuildIdentity);
        }
        if self.compiler_version.trim().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "producer.compiler_version".to_owned(),
            });
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        reject_nul("producer.compiler_version", &self.compiler_version)?;
        if let Some(build_id) = &self.build_identity {
            reject_nul("producer.build_identity", build_id)?;
        }
        for feature in &self.features {
            validate_non_empty_no_nul("producer.features", feature)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.compiler_version);
        hash_optional_str(hasher, self.build_identity.as_deref());
        hash_str_set(hasher, &self.features);
    }
}

/// Fingerprint of the actual resolved reader locale pack contents, not just its name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReaderPackFingerprint {
    /// Display/declared locale name (for example `"en"` or `"la"`).
    pub locale_name: String,
    /// SHA-256 digest of the resolved reader locale pack's serialized row image.
    ///
    /// Matches `portable_hir_input::reader_policy`'s digest over `postcard(&pack.to_image())` so
    /// modified reader rows under the same locale name always miss.
    pub rows_digest: Sha256Hex,
    /// Whether the caller explicitly forced the reader pack (for example via `--locale`).
    pub explicit_selection: bool,
    /// Whether imported library member surfaces bypassed locale projection.
    pub identity_library_member_surfaces: bool,
}

impl ReaderPackFingerprint {
    /// Build a [`ReaderPackFingerprint`] directly from a resolved [`radix_module::locale::LocalePack`].
    ///
    /// # Errors
    ///
    /// Returns [`PolicyFingerprintError::ReaderPackEncodeFailed`] if encoding the pack image fails.
    pub fn from_pack(
        locale_name: impl Into<String>,
        pack: &radix_module::locale::LocalePack,
        explicit_selection: bool,
        identity_library_member_surfaces: bool,
    ) -> Result<Self, PolicyFingerprintError> {
        Ok(Self {
            locale_name: locale_name.into(),
            rows_digest: reader_pack_rows_digest(pack)?,
            explicit_selection,
            identity_library_member_surfaces,
        })
    }

    fn check_reuse(&self) -> Result<(), PolicyDisableReason> {
        if self.locale_name.trim().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "reader.locale_name".to_owned(),
            });
        }
        if self.rows_digest.as_str().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "reader.rows_digest".to_owned(),
            });
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        reject_nul("reader.locale_name", &self.locale_name)?;
        self.rows_digest.validate("reader.rows_digest")?;
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.locale_name);
        hash_len_prefixed_str(hasher, self.rows_digest.as_str());
        hasher.update(&[
            u8::from(self.explicit_selection),
            u8::from(self.identity_library_member_surfaces),
        ]);
    }
}

/// Compute the deterministic SHA-256 digest over a resolved reader locale pack's row image.
///
/// The digest hashes `postcard::to_allocvec(&pack.to_image())` directly so it agrees byte-for-byte
/// with the single-unit portable HIR reader policy digest.
///
/// # Errors
///
/// Returns [`PolicyFingerprintError::ReaderPackEncodeFailed`] if postcard encoding fails.
pub fn reader_pack_rows_digest(
    pack: &radix_module::locale::LocalePack,
) -> Result<Sha256Hex, PolicyFingerprintError> {
    let bytes = postcard::to_allocvec(&pack.to_image()).map_err(|error| {
        PolicyFingerprintError::ReaderPackEncodeFailed {
            detail: error.to_string(),
        }
    })?;
    Ok(Sha256Hex::of_bytes(&bytes))
}

/// Effective edition and normalized source frontmatter options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourcePolicyInputs {
    /// Effective Faber language edition name (for example `"balbus"`).
    pub edition: String,
    /// Whether the edition was explicitly overridden by the caller (for example `--edition`).
    pub edition_explicit: bool,
    /// Normalized effective frontmatter key/value options sorted by key.
    pub frontmatter: BTreeMap<String, String>,
}

impl SourcePolicyInputs {
    fn check_reuse(&self) -> Result<(), PolicyDisableReason> {
        if self.edition.trim().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "source.edition".to_owned(),
            });
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        reject_nul("source.edition", &self.edition)?;
        validate_str_map(
            "source.frontmatter.key",
            "source.frontmatter.value",
            &self.frontmatter,
        )
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.edition);
        hasher.update(&[u8::from(self.edition_explicit)]);
        hash_str_map(hasher, &self.frontmatter);
    }
}

/// Driver command mode affecting analysis, admission, diagnostics, or lowering behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandMode {
    /// `faber check`
    Check,
    /// `faber build`
    Build,
    /// `faber emit`
    Emit,
    /// `faber test`
    Test,
    /// `faber run`
    Run,
}

impl CommandMode {
    const fn tag_byte(self) -> u8 {
        match self {
            Self::Check => 1,
            Self::Build => 2,
            Self::Emit => 3,
            Self::Test => 4,
            Self::Run => 5,
        }
    }
}

/// Tri-state diagnostic enforcement level for one selector rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticLevelPolicy {
    /// Suppress matching non-error diagnostics.
    Allow,
    /// Emit matching non-error diagnostics as warnings.
    Warn,
    /// Promote matching non-error diagnostics to errors.
    Deny,
}

impl DiagnosticLevelPolicy {
    const fn tag_byte(self) -> u8 {
        match self {
            Self::Allow => 1,
            Self::Warn => 2,
            Self::Deny => 3,
        }
    }
}

/// One ordered diagnostic selector rule (later matching rules override earlier rules).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticPolicyRule {
    /// Canonical diagnostic group or code selector string (for example `"deprecated"`, `"W0005"`).
    pub selector: String,
    /// Enforcement level applied when `selector` matches.
    pub level: DiagnosticLevelPolicy,
}

impl DiagnosticPolicyRule {
    fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        validate_non_empty_no_nul("mode.rules.selector", &self.selector)
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.selector);
        hasher.update(&[self.level.tag_byte()]);
    }
}

/// Upper bound applied to non-error diagnostics (for example when compiling providers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticCapPolicy {
    /// No cap applied.
    None,
    /// Suppress all non-error diagnostics.
    Allow,
    /// Cap promoted non-error diagnostics at warning severity.
    Warn,
}

impl DiagnosticCapPolicy {
    const fn tag_byte(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Allow => 1,
            Self::Warn => 2,
        }
    }
}

/// Command mode, test mode flags, diagnostic enforcement policy, and lint settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeAndLintPolicy {
    /// Active CLI/driver command mode (`check`/`build`/`emit`/`test`/`run`).
    pub command_mode: CommandMode,
    /// Whether compilation is analyzing a synthesized test section.
    pub is_test_section: bool,
    /// Optional self-test import specifier active during test compilation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_test_import: Option<String>,
    /// Whether warnings are promoted to errors (`--deny-warnings`).
    pub deny_warnings: bool,
    /// Whether deprecation advisories/warnings are promoted to errors (`--deny-deprecated`).
    pub deny_deprecated: bool,
    /// Ordered diagnostic selector rules preserving precedence order.
    pub rules: Vec<DiagnosticPolicyRule>,
    /// Optional upper bound for non-error diagnostics.
    pub cap: DiagnosticCapPolicy,
    /// Optional cognitive complexity warning budget (`Some(0)` differs from `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complexity_budget: Option<u32>,
    /// Optional kernel complexity warning budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_complexity_budget: Option<u32>,
    /// Optional header-comment line warning budget (`Some(0)` disables `W0070`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header_comment_budget: Option<u32>,
    /// Advisory route-to-spellings map used for lint classification.
    pub lint_annotation_bindings: BTreeMap<String, BTreeSet<String>>,
}

impl ModeAndLintPolicy {
    /// Populate the diagnostic enforcement fields from a driver [`radix_module::driver::DiagnosticPolicy`].
    #[must_use]
    pub fn with_driver_diagnostic_policy(
        mut self,
        policy: &radix_module::driver::DiagnosticPolicy,
    ) -> Self {
        use radix_module::driver::{CapLevel, DiagnosticLevel};
        self.deny_warnings = policy.deny_warnings;
        self.deny_deprecated = policy.deny_deprecated;
        self.rules = policy
            .rules
            .iter()
            .map(|rule| DiagnosticPolicyRule {
                selector: rule.selector.to_string(),
                level: match rule.level {
                    DiagnosticLevel::Allow => DiagnosticLevelPolicy::Allow,
                    DiagnosticLevel::Warn => DiagnosticLevelPolicy::Warn,
                    DiagnosticLevel::Deny => DiagnosticLevelPolicy::Deny,
                },
            })
            .collect();
        self.cap = match policy.cap {
            None => DiagnosticCapPolicy::None,
            Some(CapLevel::Allow) => DiagnosticCapPolicy::Allow,
            Some(CapLevel::Warn) => DiagnosticCapPolicy::Warn,
        };
        self
    }

    fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        if let Some(import_spec) = &self.self_test_import {
            validate_non_empty_no_nul("mode.self_test_import", import_spec)?;
        }
        for rule in &self.rules {
            rule.validate_structure()?;
        }
        for (route, spellings) in &self.lint_annotation_bindings {
            validate_non_empty_no_nul("mode.lint_annotation_bindings.key", route)?;
            for spelling in spellings {
                validate_non_empty_no_nul("mode.lint_annotation_bindings.value", spelling)?;
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[
            self.command_mode.tag_byte(),
            u8::from(self.is_test_section),
            u8::from(self.deny_warnings),
            u8::from(self.deny_deprecated),
            self.cap.tag_byte(),
        ]);
        hash_optional_str(hasher, self.self_test_import.as_deref());
        hasher.update(&(self.rules.len() as u64).to_be_bytes());
        for rule in &self.rules {
            rule.hash_into(hasher);
        }
        hash_optional_u32(hasher, self.complexity_budget);
        hash_optional_u32(hasher, self.kernel_complexity_budget);
        hash_optional_u32(hasher, self.header_comment_budget);
        hasher.update(&(self.lint_annotation_bindings.len() as u64).to_be_bytes());
        for (route, spellings) in &self.lint_annotation_bindings {
            hash_len_prefixed_str(hasher, route);
            hash_str_set(hasher, spellings);
        }
    }
}

/// Tier schema profile, wire-shape digest, and effective lowering switches.
#[allow(clippy::struct_excessive_bools)] // WHY: each policy switch is an independent cache input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierLoweringPolicy {
    /// Tier schema version, provider carriage mode (`IncludeCarried`/`OmitCarried`/`NotApplicable`),
    /// and tier-specific policy (HIR `host_float_widen`/`init_mode`, MIR kernel/helper/range-guard
    /// switches, AIR transform profile, LIR host profile, KIR profile, IFACE locale flag).
    pub profile: TierProfile,
    /// SHA-256 digest representing the tier codec/wire-shape layout.
    pub wire_shape_digest: Sha256Hex,
    /// Explicit MIR edge-guard omission switch (for example negotiated plugin or CLI flag).
    pub omit_mir_edge_guard: bool,
    /// Kernel safe switch (`--safe`): forces default kernel tier.
    pub deny_kernel_tiers: bool,
    /// Kernel determinism switch (`--deterministic`).
    pub deterministic_kernels: bool,
    /// Whether native routine providers are disabled (`--providers-none`).
    pub providers_none: bool,
    /// Whether AIR op fusion is skipped (`--no-fuse`).
    pub no_fuse: bool,
    /// Whether parameter access markers are preserved on imported signatures.
    pub preserve_imported_param_access_markers: bool,
    /// Whether signature-only bodyless functions are permitted.
    pub allow_bodyless_functions: bool,
    /// Policy name for cross-module numeric-generic specialization.
    pub cross_module_numeric_specialize: String,
    /// Device helper admission mode name (`"explicit"` or `"eligible"`).
    pub device_mode: String,
    /// Kernel lowering mode name (`"device"` or `"host"`).
    pub kernel_lowering: String,
    /// Optional chunked device streaming backing size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_chunk_bytes: Option<u64>,
    /// Additional sorted lowering switches not captured by dedicated fields.
    pub extra_lowering_switches: BTreeMap<String, String>,
}

impl TierLoweringPolicy {
    fn check_reuse(&self) -> Result<(), PolicyDisableReason> {
        if self.wire_shape_digest.as_str().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "tier_lowering.wire_shape_digest".to_owned(),
            });
        }
        if self.cross_module_numeric_specialize.trim().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "tier_lowering.cross_module_numeric_specialize".to_owned(),
            });
        }
        if self.device_mode.trim().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "tier_lowering.device_mode".to_owned(),
            });
        }
        if self.kernel_lowering.trim().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "tier_lowering.kernel_lowering".to_owned(),
            });
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        self.profile.validate()?;
        self.wire_shape_digest
            .validate("tier_lowering.wire_shape_digest")?;
        reject_nul(
            "tier_lowering.cross_module_numeric_specialize",
            &self.cross_module_numeric_specialize,
        )?;
        reject_nul("tier_lowering.device_mode", &self.device_mode)?;
        reject_nul("tier_lowering.kernel_lowering", &self.kernel_lowering)?;
        validate_str_map(
            "tier_lowering.extra_lowering_switches.key",
            "tier_lowering.extra_lowering_switches.value",
            &self.extra_lowering_switches,
        )
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        self.profile.hash_into(hasher);
        hash_len_prefixed_str(hasher, self.wire_shape_digest.as_str());
        hasher.update(&[
            u8::from(self.omit_mir_edge_guard),
            u8::from(self.deny_kernel_tiers),
            u8::from(self.deterministic_kernels),
            u8::from(self.providers_none),
            u8::from(self.no_fuse),
            u8::from(self.preserve_imported_param_access_markers),
            u8::from(self.allow_bodyless_functions),
        ]);
        hash_len_prefixed_str(hasher, &self.cross_module_numeric_specialize);
        hash_len_prefixed_str(hasher, &self.device_mode);
        hash_len_prefixed_str(hasher, &self.kernel_lowering);
        hash_optional_u64(hasher, self.stream_chunk_bytes);
        hash_str_map(hasher, &self.extra_lowering_switches);
    }
}

/// Effective target identity, plugin compatibility identity, target knobs, and route bindings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetPolicyInputs {
    /// Effective target identity string (for example `"hir-fhir"`, `"hir-rust"`, `"clif"`).
    pub target_identity: String,
    /// Whether the target was explicitly selected rather than an implicit default.
    pub target_explicit: bool,
    /// Optional external emitter/plugin compatibility identity string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_compatibility: Option<String>,
    /// Sorted target-specific configuration knobs (worker count, host environment, etc.).
    pub target_knobs: BTreeMap<String, String>,
    /// Explicit route-to-callee bindings for target-bound emission.
    pub function_bindings: BTreeMap<String, String>,
    /// Explicit route-to-type bindings for target-bound emission.
    pub type_bindings: BTreeMap<String, String>,
    /// Explicit route-to-annotation bindings for target-bound emission.
    pub annotation_bindings: BTreeMap<String, String>,
    /// Whether target bindings were explicitly supplied by the caller.
    pub target_bindings_explicit: bool,
}

impl TargetPolicyInputs {
    fn check_reuse(&self) -> Result<(), PolicyDisableReason> {
        if self.target_identity.trim().is_empty() {
            return Err(PolicyDisableReason::MissingRequiredField {
                field: "target.target_identity".to_owned(),
            });
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        reject_nul("target.target_identity", &self.target_identity)?;
        if let Some(plugin) = &self.plugin_compatibility {
            validate_non_empty_no_nul("target.plugin_compatibility", plugin)?;
        }
        validate_str_map(
            "target.target_knobs.key",
            "target.target_knobs.value",
            &self.target_knobs,
        )?;
        validate_str_map(
            "target.function_bindings.key",
            "target.function_bindings.value",
            &self.function_bindings,
        )?;
        validate_str_map(
            "target.type_bindings.key",
            "target.type_bindings.value",
            &self.type_bindings,
        )?;
        validate_str_map(
            "target.annotation_bindings.key",
            "target.annotation_bindings.value",
            &self.annotation_bindings,
        )
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.target_identity);
        hasher.update(&[
            u8::from(self.target_explicit),
            u8::from(self.target_bindings_explicit),
        ]);
        hash_optional_str(hasher, self.plugin_compatibility.as_deref());
        hash_str_map(hasher, &self.target_knobs);
        hash_str_map(hasher, &self.function_bindings);
        hash_str_map(hasher, &self.type_bindings);
        hash_str_map(hasher, &self.annotation_bindings);
    }
}

/// Complete versioned record of effective policy and non-source inputs for cache keying.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectivePolicyFingerprint {
    /// Contract schema version; must equal [`POLICY_FINGERPRINT_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Compiler producer version, build identity, and sorted compiled feature set.
    pub producer: ProducerIdentity,
    /// Actual resolved reader locale pack content digest and selection flags.
    pub reader: ReaderPackFingerprint,
    /// Effective language edition and normalized source frontmatter options.
    pub source: SourcePolicyInputs,
    /// Command mode, test mode flags, diagnostic enforcement, and lint policy.
    pub mode: ModeAndLintPolicy,
    /// Normalized logical embed path to content SHA-256 digest map (`@embed` / asset bytes).
    pub embedded_inputs: BTreeMap<String, Sha256Hex>,
    /// Tier schema profile, wire-shape hash, and effective lowering switches.
    pub tier_lowering: TierLoweringPolicy,
    /// Effective target identity, plugin compatibility identity, target knobs, and bindings.
    pub target: TargetPolicyInputs,
    /// Fail-closed flag set whenever an undeclared or untracked input read was observed.
    pub untracked_inputs_observed: bool,
    /// Optional detail describing why `untracked_inputs_observed` was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub untracked_inputs_detail: Option<String>,
}

impl EffectivePolicyFingerprint {
    /// Normalize `raw_path` and insert the SHA-256 digest of `bytes` into `embedded_inputs`.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyFingerprintError::UnnormalizedEmbedPath`] if `raw_path` cannot be
    /// normalized into a safe relative forward-slash path.
    pub fn insert_embedded_bytes(
        &mut self,
        raw_path: &str,
        bytes: &[u8],
    ) -> Result<(), PolicyFingerprintError> {
        let normalized = normalize_source_path(raw_path).map_err(|_| {
            PolicyFingerprintError::UnnormalizedEmbedPath {
                path: raw_path.to_owned(),
            }
        })?;
        self.embedded_inputs
            .insert(normalized, Sha256Hex::of_bytes(bytes));
        Ok(())
    }

    /// Evaluate whether cache reuse is enabled (fail-closed) and return the digest if so.
    ///
    /// Any schema mismatch, unknown/empty producer build identity, missing required field,
    /// invalid digest/path, or observed untracked read yields [`ReuseEligibility::Disabled`].
    #[must_use]
    pub fn reuse_eligibility(&self) -> ReuseEligibility {
        match self.compute_digest() {
            Ok(digest) => ReuseEligibility::Enabled(digest),
            Err(PolicyFingerprintError::ReuseDisabled(reason)) => {
                ReuseEligibility::Disabled(reason)
            }
            Err(PolicyFingerprintError::UnsupportedSchemaVersion { found, expected }) => {
                ReuseEligibility::Disabled(PolicyDisableReason::UnsupportedSchemaVersion {
                    found,
                    expected,
                })
            }
            Err(PolicyFingerprintError::InvalidDigest { field, found }) => {
                ReuseEligibility::Disabled(PolicyDisableReason::InvalidField {
                    field: field.to_owned(),
                    detail: format!("invalid SHA-256 hex digest `{found}`"),
                })
            }
            Err(PolicyFingerprintError::InvalidField { field, detail }) => {
                ReuseEligibility::Disabled(PolicyDisableReason::InvalidField {
                    field: field.to_owned(),
                    detail,
                })
            }
            Err(PolicyFingerprintError::UnnormalizedEmbedPath { path }) => {
                ReuseEligibility::Disabled(PolicyDisableReason::InvalidField {
                    field: "embedded_inputs".to_owned(),
                    detail: format!("unnormalized embed path `{path}`"),
                })
            }
            Err(PolicyFingerprintError::Contract(error)) => {
                ReuseEligibility::Disabled(PolicyDisableReason::InvalidField {
                    field: "tier_lowering.profile".to_owned(),
                    detail: error.to_string(),
                })
            }
            Err(
                PolicyFingerprintError::InvalidEncoding { detail }
                | PolicyFingerprintError::ReaderPackEncodeFailed { detail },
            ) => ReuseEligibility::Disabled(PolicyDisableReason::InvalidField {
                field: "policy_fingerprint".to_owned(),
                detail,
            }),
        }
    }

    /// Validate schema, fail-closed reuse rules, and structural invariants, then compute the
    /// deterministic domain-separated SHA-256 fingerprint digest.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyFingerprintError::UnsupportedSchemaVersion`] on version mismatch,
    /// [`PolicyFingerprintError::ReuseDisabled`] when producer build identity is unknown, required
    /// fields are missing, or untracked reads were observed, or validation errors on malformed
    /// digests, paths, or strings.
    pub fn compute_digest(&self) -> Result<Sha256Hex, PolicyFingerprintError> {
        self.validate_schema_version()?;
        self.check_reuse_rules()?;
        self.validate_structure()?;

        let mut hasher = handroll::Sha256::new();
        hasher.update(POLICY_FINGERPRINT_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        self.producer.hash_into(&mut hasher);
        self.reader.hash_into(&mut hasher);
        self.source.hash_into(&mut hasher);
        self.mode.hash_into(&mut hasher);
        hash_digest_map(&mut hasher, &self.embedded_inputs);
        self.tier_lowering.hash_into(&mut hasher);
        self.target.hash_into(&mut hasher);
        hasher.update(&[u8::from(self.untracked_inputs_observed)]);
        hash_optional_str(&mut hasher, self.untracked_inputs_detail.as_deref());
        Ok(Sha256Hex::from_hasher(hasher))
    }

    /// Validate structural invariants without failing on reuse-disabling policy flags.
    ///
    /// This allows callers to serialize and inspect records whose `build_identity` is unknown or
    /// where `untracked_inputs_observed` is `true`; reuse remains strictly blocked by
    /// [`Self::compute_digest`] and [`Self::reuse_eligibility`].
    ///
    /// # Errors
    ///
    /// Returns [`PolicyFingerprintError`] on schema mismatch or malformed fields/digests/paths.
    pub fn validate_structure(&self) -> Result<(), PolicyFingerprintError> {
        self.validate_schema_version()?;
        self.producer.validate_structure()?;
        self.reader.validate_structure()?;
        self.source.validate_structure()?;
        self.mode.validate_structure()?;
        for (path, digest) in &self.embedded_inputs {
            validate_normalized_source_path("embedded_inputs.path", path).map_err(|_| {
                PolicyFingerprintError::UnnormalizedEmbedPath { path: path.clone() }
            })?;
            digest.validate("embedded_inputs.digest")?;
        }
        self.tier_lowering.validate_structure()?;
        self.target.validate_structure()?;
        if let Some(detail) = &self.untracked_inputs_detail {
            reject_nul("untracked_inputs_detail", detail)?;
        }
        Ok(())
    }

    /// Serialize this policy fingerprint record to deterministic canonical JSON.
    ///
    /// Structural invariants are checked; records with reuse disabled may still be serialized so
    /// diagnostics and manifests can persist the reason accurately.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyFingerprintError`] if structural validation or serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, PolicyFingerprintError> {
        self.validate_structure()?;
        serde_json::to_string(self).map_err(|error| PolicyFingerprintError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Deserialize and structurally validate a canonical JSON [`EffectivePolicyFingerprint`].
    ///
    /// Checks `schema_version` and required top-level fields before full decoding so future schema
    /// versions report [`PolicyFingerprintError::UnsupportedSchemaVersion`] and omitted required
    /// fields report [`PolicyFingerprintError::ReuseDisabled`] with
    /// [`PolicyDisableReason::MissingRequiredField`].
    ///
    /// # Errors
    ///
    /// Returns [`PolicyFingerprintError`] on malformed JSON, unsupported schema version, missing
    /// required field, unknown fields, or structural validation failures.
    pub fn from_canonical_json(input: &str) -> Result<Self, PolicyFingerprintError> {
        let value: serde_json::Value = serde_json::from_str(input).map_err(|error| {
            PolicyFingerprintError::InvalidEncoding {
                detail: error.to_string(),
            }
        })?;
        let object = value
            .as_object()
            .ok_or_else(|| PolicyFingerprintError::InvalidEncoding {
                detail: "policy fingerprint root must be a JSON object".to_owned(),
            })?;
        let raw_version = object.get("schema_version").ok_or_else(|| {
            PolicyFingerprintError::ReuseDisabled(PolicyDisableReason::MissingRequiredField {
                field: "schema_version".to_owned(),
            })
        })?;
        let version_u64 =
            raw_version
                .as_u64()
                .ok_or_else(|| PolicyFingerprintError::InvalidField {
                    field: "schema_version",
                    detail: format!("expected unsigned integer, found {raw_version}"),
                })?;
        let found =
            u32::try_from(version_u64).map_err(|_| PolicyFingerprintError::InvalidField {
                field: "schema_version",
                detail: format!("schema_version {version_u64} exceeds u32::MAX"),
            })?;
        if found != POLICY_FINGERPRINT_SCHEMA_VERSION {
            return Err(PolicyFingerprintError::UnsupportedSchemaVersion {
                found,
                expected: POLICY_FINGERPRINT_SCHEMA_VERSION,
            });
        }
        for required in REQUIRED_TOP_LEVEL_FIELDS {
            if !object.contains_key(required) {
                return Err(PolicyFingerprintError::ReuseDisabled(
                    PolicyDisableReason::MissingRequiredField {
                        field: required.to_owned(),
                    },
                ));
            }
        }
        let record: Self = serde_json::from_value(value).map_err(|error| {
            PolicyFingerprintError::InvalidEncoding {
                detail: error.to_string(),
            }
        })?;
        record.validate_structure()?;
        Ok(record)
    }

    fn validate_schema_version(&self) -> Result<(), PolicyFingerprintError> {
        if self.schema_version != POLICY_FINGERPRINT_SCHEMA_VERSION {
            return Err(PolicyFingerprintError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: POLICY_FINGERPRINT_SCHEMA_VERSION,
            });
        }
        Ok(())
    }

    fn check_reuse_rules(&self) -> Result<(), PolicyFingerprintError> {
        self.producer
            .check_reuse()
            .map_err(PolicyFingerprintError::ReuseDisabled)?;
        self.reader
            .check_reuse()
            .map_err(PolicyFingerprintError::ReuseDisabled)?;
        self.source
            .check_reuse()
            .map_err(PolicyFingerprintError::ReuseDisabled)?;
        self.tier_lowering
            .check_reuse()
            .map_err(PolicyFingerprintError::ReuseDisabled)?;
        self.target
            .check_reuse()
            .map_err(PolicyFingerprintError::ReuseDisabled)?;
        if self.untracked_inputs_observed {
            return Err(PolicyFingerprintError::ReuseDisabled(
                PolicyDisableReason::UntrackedInputsObserved {
                    detail: self.untracked_inputs_detail.clone(),
                },
            ));
        }
        Ok(())
    }
}

fn is_known_build_identity(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("unknown")
}

fn reject_nul(field: &'static str, value: &str) -> Result<(), PolicyFingerprintError> {
    if value.contains('\0') {
        return Err(PolicyFingerprintError::InvalidField {
            field,
            detail: "must not contain NUL bytes".to_owned(),
        });
    }
    Ok(())
}

fn validate_non_empty_no_nul(
    field: &'static str,
    value: &str,
) -> Result<(), PolicyFingerprintError> {
    if value.is_empty() {
        return Err(PolicyFingerprintError::InvalidField {
            field,
            detail: "must not be empty".to_owned(),
        });
    }
    reject_nul(field, value)
}

fn validate_str_map(
    key_field: &'static str,
    value_field: &'static str,
    map: &BTreeMap<String, String>,
) -> Result<(), PolicyFingerprintError> {
    for (key, value) in map {
        validate_non_empty_no_nul(key_field, key)?;
        reject_nul(value_field, value)?;
    }
    Ok(())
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

fn hash_optional_u32(hasher: &mut handroll::Sha256, value: Option<u32>) {
    match value {
        Some(number) => {
            hasher.update(&[1]);
            hasher.update(&number.to_be_bytes());
        }
        None => hasher.update(&[0]),
    }
}

fn hash_optional_u64(hasher: &mut handroll::Sha256, value: Option<u64>) {
    match value {
        Some(number) => {
            hasher.update(&[1]);
            hasher.update(&number.to_be_bytes());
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

#[cfg(test)]
#[path = "policy_fingerprint_test.rs"]
mod policy_fingerprint_test;
