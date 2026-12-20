//! Structured diagnostic capture, replay, policy evaluation, and locale-independent rendering
//! for warning-bearing IR cache hits (G4, #348).
//!
//! Warning-bearing hits are admitted **only** when current diagnostics can be reproduced exactly:
//!
//! - Structured diagnostic identity (`diagnostic_id`, catalog `code`, [`DiagnosticPhase`],
//!   [`PhaseErrorKind`], ordered named arguments, file attribution, byte span, one-based
//!   line/column coordinates, baseline pre-policy severity, and deprecation/envelope markers) is
//!   persisted strictly **outside** normalized semantic interface digests so blank-line shifts
//!   never corrupt semantic summaries while coordinate shifts are strictly caught and rejected.
//! - Rendered English/Latin prose is **never** stored as truth for catalogued diagnostics; output
//!   prose is always rendered fresh through the active [`LocalePack`] at replay time.
//! - Replay evaluates the live [`DiagnosticPolicy`] (and lexical `@ faber allow/warn/deny(...)`
//!   scopes) against each diagnostic's recorded baseline severity, so a warning-bearing hit
//!   promotes cleanly to `Severity::Error` under `deny-warnings`, `deny-deprecated`, or explicit
//!   `--deny` rules, and suppresses cleanly under `--allow`.
//! - Every unproven condition fails closed with a typed [`DiagnosticReplayMissReason`]:
//!   - Incomplete suppressed facts (`suppressed_facts_complete == false`)
//!   - Source coordinate shifts or span/line/column mismatches
//!   - Edition, lint budget, deprecation state, or scoped directive changes
//!   - Untracked dependencies or failed providers (preventing duplicated or lost dependent errors)
//!   - Corrupted digests, unsupported schema versions, unpreserved fixes, or unknown argument keys

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use radix_module::diagnostics::{
    Diagnostic, DiagnosticArg, DiagnosticId, DiagnosticPhase, PhaseErrorKind, Severity, Span,
    lookup_by_code, render_expanded_with_pack, render_message_with_pack, render_plain_with_pack,
};
use radix_module::driver::{
    CapLevel, Config, DiagnosticLevel, DiagnosticPolicy, DiagnosticRule, DiagnosticSelector,
};
use radix_module::locale::LocalePack;
use radix_module::syntax::DiagnosticDirectiveLevel;
use radix_semantic::ScopedPolicyDirective;
use serde::{Deserialize, Serialize};

use super::{
    BlobReadOutcome, BlobStore, CachedDiagnosticSpan, DiagnosticCapPolicy, DiagnosticLevelPolicy,
    DiagnosticPolicyRule, PayloadDigest, PayloadEncoding, Sha256Hex, StoreContractError,
    hash_len_prefixed_str, validate_non_empty_field, validate_normalized_source_path,
};

/// Schema version of [`DiagnosticReplayRecord`].
pub const DIAGNOSTIC_REPLAY_SCHEMA_VERSION: u32 = 1;

const DIAGNOSTIC_REPLAY_DOMAIN_V1: &[u8] = b"faber.ir-cache.diagnostic-replay.v1\0";
const DEPRECATION_POLICY_DOMAIN_V1: &[u8] = b"faber.ir-cache.deprecation-policy.v1\0";

/// Sorted static table of known [`DiagnosticArg::name`] keys so deserialized facts reconstruct
/// real [`Diagnostic`] values without heap-leaking arbitrary strings.
///
/// Unknown argument names fail closed with [`DiagnosticReplayMissReason::UnreconstructableArg`].
const KNOWN_DIAGNOSTIC_ARG_NAMES: &[&str] = &[
    "accepted",
    "actual",
    "actual_count",
    "alias",
    "annotation",
    "annotation_posture",
    "arg_index",
    "argument",
    "argument_count",
    "arity",
    "artifact",
    "assertion",
    "available_modules",
    "avoidable",
    "axis",
    "bare",
    "base",
    "binder",
    "binding",
    "binding_end",
    "binding_kind",
    "binding_operator",
    "binding_start",
    "block",
    "bound",
    "budget",
    "budget_bytes",
    "budget_ms",
    "buffer",
    "buffer_id",
    "builtin",
    "cache_dir",
    "callee",
    "caller",
    "canonical_name",
    "capture",
    "capture_name",
    "capture_span",
    "capture_spans",
    "captured",
    "captures",
    "case",
    "casu",
    "category",
    "causa",
    "cause_issue",
    "chain",
    "char",
    "character",
    "child",
    "chunk",
    "chunk_bytes",
    "chunk_steps",
    "class",
    "cleanup_error",
    "code",
    "code_object_processor",
    "collection",
    "column",
    "comment",
    "companion",
    "complexity_branches",
    "complexity_closures",
    "complexity_handlers",
    "complexity_logical",
    "complexity_loops",
    "complexity_nesting",
    "compute_capability",
    "configured_entry",
    "console",
    "construct",
    "context",
    "contract",
    "count",
    "counter",
    "cycle",
    "def_id",
    "def_name",
    "definition_end",
    "definition_start",
    "delimiter",
    "dependencies",
    "dependency",
    "deprecation_note",
    "deprecation_replacement",
    "deprecation_retired",
    "deprecation_since",
    "destination",
    "detail",
    "detected",
    "device",
    "device_class",
    "device_processor",
    "direction",
    "discovered",
    "discovery",
    "do",
    "domain",
    "driver_call",
    "driver_error_name",
    "driver_error_string",
    "dtype",
    "each",
    "edition",
    "effect",
    "element",
    "element_count",
    "elf_machine",
    "embedded_locales",
    "end",
    "entry",
    "ergo",
    "error",
    "escape",
    "existing",
    "existing_alias",
    "exit_class",
    "exit_status",
    "expected",
    "expected_count",
    "expected_elf_machine",
    "expected_mode",
    "expected_path",
    "explicit_class",
    "explicit_selection",
    "export",
    "extent",
    "fac_body",
    "family",
    "feature",
    "field",
    "first",
    "first_line",
    "flag",
    "forced_by",
    "form",
    "format",
    "found",
    "found_mode",
    "free_bytes",
    "free_error",
    "from",
    "frontmatter",
    "frontmatter_value",
    "functio",
    "function",
    "function_id",
    "genus",
    "glyph",
    "head",
    "healthy_devices",
    "hint",
    "host",
    "host_schema",
    "identifier",
    "import",
    "import_path",
    "include",
    "incoming",
    "index",
    "installation",
    "issue",
    "kernel",
    "key",
    "keyword",
    "kind",
    "known_modules",
    "label",
    "label_operator",
    "lacking",
    "lane",
    "launch_entry",
    "layout",
    "leaf",
    "legacy_message",
    "lege",
    "level",
    "library",
    "library_home",
    "limit",
    "line",
    "lines",
    "load_failures",
    "locale",
    "locale_id",
    "manifest",
    "manifest_path",
    "manifest_value",
    "marker",
    "max_in_flight",
    "member",
    "members",
    "message",
    "method",
    "min_compute_capability",
    "missing",
    "missing_field",
    "missing_note",
    "modifier",
    "module",
    "module_path",
    "name",
    "namespace",
    "natural",
    "observed",
    "old",
    "op",
    "operand",
    "operation",
    "operator",
    "operators",
    "option",
    "origin_argument",
    "output_count",
    "overlap",
    "owner",
    "pack",
    "package",
    "param",
    "parameter",
    "parameter_index",
    "parameter_width_bytes",
    "parsed",
    "part",
    "partition",
    "partitions",
    "path",
    "pattern",
    "phase",
    "placement",
    "plugin",
    "plugin_schema",
    "policy",
    "policy_limit_bytes",
    "policy_param",
    "position",
    "predicate",
    "prefix",
    "previous_span",
    "prior",
    "privata",
    "proba",
    "probandum",
    "probe",
    "promissum",
    "provider",
    "publica",
    "radix_typus_braced",
    "range",
    "range_arg",
    "reader",
    "reads",
    "reason",
    "reasons",
    "recovery",
    "refusal",
    "refusal_class",
    "refusal_note",
    "rejected",
    "release_error",
    "remap_reason",
    "remediation",
    "rename",
    "replacement",
    "replacement_key",
    "replica_rule",
    "requested_bytes",
    "required",
    "requirement",
    "requires_device",
    "retired",
    "role",
    "route",
    "runtime_facts",
    "score",
    "scripts",
    "second",
    "segment",
    "selected",
    "selection",
    "selector",
    "session_version",
    "setup",
    "shape",
    "site",
    "size",
    "size_param",
    "slab_rule",
    "slot",
    "sort",
    "source",
    "source_count",
    "source_partition",
    "source_root",
    "span",
    "span_end",
    "span_start",
    "specifier",
    "spelling",
    "stage",
    "start",
    "statement",
    "status",
    "step",
    "stream_chunk_bytes",
    "style",
    "sugar",
    "suggestion",
    "suite",
    "supplied_inline_bytes",
    "supported_source_roots",
    "surface",
    "sync_failure",
    "table",
    "target",
    "test",
    "thing",
    "threads",
    "tier",
    "to",
    "top",
    "total_bytes",
    "type",
    "valor",
    "value",
    "version",
    "width",
    "wildcard",
    "word",
    "writable",
    "writer",
    "written_posture",
];

/// Owned canonical severity label persisted in [`ReplayedDiagnosticFact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayedSeverity {
    /// Fatal error diagnostic.
    Error,
    /// Non-fatal warning diagnostic.
    Warning,
    /// Informational advisory diagnostic.
    Info,
}

impl ReplayedSeverity {
    /// Convert from live compiler [`Severity`].
    #[must_use]
    pub const fn from_severity(severity: Severity) -> Self {
        match severity {
            Severity::Error => Self::Error,
            Severity::Warning => Self::Warning,
            Severity::Info => Self::Info,
        }
    }

    /// Convert to live compiler [`Severity`].
    #[must_use]
    pub const fn to_severity(self) -> Severity {
        match self {
            Self::Error => Severity::Error,
            Self::Warning => Severity::Warning,
            Self::Info => Severity::Info,
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Error => 1,
            Self::Warning => 2,
            Self::Info => 3,
        }
    }
}

/// Compilation stage owning a recorded diagnostic so replay re-emits at the matching stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticStage {
    /// Source loading or frontmatter peeling.
    Load,
    /// Lexing / tokenization.
    Lex,
    /// Parsing.
    Parse,
    /// Name resolution.
    Resolve,
    /// AST-to-HIR lowering.
    Lower,
    /// Type checking.
    Typecheck,
    /// Semantic analysis and lint passes.
    Analysis,
    /// Package-wide route / interface checks.
    PackageRouteCheck,
    /// MIR lowering or validation.
    Mir,
    /// Code generation.
    Codegen,
    /// CLI / tooling diagnostics.
    Tool,
}

impl DiagnosticStage {
    /// Map a [`DiagnosticPhase`] to its canonical replay stage.
    #[must_use]
    pub const fn from_phase(phase: DiagnosticPhase) -> Self {
        match phase {
            DiagnosticPhase::Io => Self::Load,
            DiagnosticPhase::Lex => Self::Lex,
            DiagnosticPhase::Parse => Self::Parse,
            DiagnosticPhase::Resolve => Self::Resolve,
            DiagnosticPhase::Lower => Self::Lower,
            DiagnosticPhase::Typecheck => Self::Typecheck,
            DiagnosticPhase::Analysis => Self::Analysis,
            DiagnosticPhase::Mir => Self::Mir,
            DiagnosticPhase::Codegen => Self::Codegen,
            DiagnosticPhase::Tool => Self::Tool,
        }
    }

    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::Lex => "lex",
            Self::Parse => "parse",
            Self::Resolve => "resolve",
            Self::Lower => "lower",
            Self::Typecheck => "typecheck",
            Self::Analysis => "analysis",
            Self::PackageRouteCheck => "package_route_check",
            Self::Mir => "mir",
            Self::Codegen => "codegen",
            Self::Tool => "tool",
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Load => 1,
            Self::Lex => 2,
            Self::Parse => 3,
            Self::Resolve => 4,
            Self::Lower => 5,
            Self::Typecheck => 6,
            Self::Analysis => 7,
            Self::PackageRouteCheck => 8,
            Self::Mir => 9,
            Self::Codegen => 10,
            Self::Tool => 11,
        }
    }
}

/// Owned directive level for a recorded lexical `@ faber allow/warn/deny(...)` scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordedDirectiveLevel {
    /// `@ faber allow(...)`
    Allow,
    /// `@ faber warn(...)`
    Warn,
    /// `@ faber deny(...)`
    Deny,
}

impl RecordedDirectiveLevel {
    /// Convert from AST [`DiagnosticDirectiveLevel`].
    #[must_use]
    pub const fn from_ast(level: DiagnosticDirectiveLevel) -> Self {
        match level {
            DiagnosticDirectiveLevel::Allow => Self::Allow,
            DiagnosticDirectiveLevel::Warn => Self::Warn,
            DiagnosticDirectiveLevel::Deny => Self::Deny,
        }
    }

    /// Convert to AST [`DiagnosticDirectiveLevel`].
    #[must_use]
    pub const fn to_ast(self) -> DiagnosticDirectiveLevel {
        match self {
            Self::Allow => DiagnosticDirectiveLevel::Allow,
            Self::Warn => DiagnosticDirectiveLevel::Warn,
            Self::Deny => DiagnosticDirectiveLevel::Deny,
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Allow => 1,
            Self::Warn => 2,
            Self::Deny => 3,
        }
    }
}

/// Controls whether lexical `@ faber allow/warn/deny(...)` scopes apply to all diagnostics
/// (single-module driver) or only `DeprecatedApiUse` (package `analyze_package` +
/// `apply_remaining_diagnostic_policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticPolicyScopeMode {
    /// Apply lexical scopes to every non-error diagnostic (matches `driver::compile_analyzed`).
    WithScopes,
    /// Apply lexical scopes only to `DeprecatedApiUse`, matching `analyze_package` followed by
    /// `apply_remaining_diagnostic_policy`.
    DeprecatedOnlyWithScopes,
}

impl DiagnosticPolicyScopeMode {
    const fn tag_byte(self) -> u8 {
        match self {
            Self::WithScopes => 1,
            Self::DeprecatedOnlyWithScopes => 2,
        }
    }
}

/// Serialized lexical `@ faber allow/warn/deny(...)` directive anchored to original byte offsets.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedScopedPolicy {
    /// Lexical byte range covered by this directive (`0..u32::MAX` for module `regio`).
    pub scope_span: CachedDiagnosticSpan,
    /// Directive enforcement level.
    pub level: RecordedDirectiveLevel,
    /// Validated diagnostic group or code selectors in declaration order.
    pub targets: Vec<String>,
}

impl RecordedScopedPolicy {
    /// Capture from a live semantic [`ScopedPolicyDirective`].
    #[must_use]
    pub fn from_semantic(directive: &ScopedPolicyDirective) -> Self {
        Self {
            scope_span: CachedDiagnosticSpan {
                start: directive.scope_span.start,
                end: directive.scope_span.end,
            },
            level: RecordedDirectiveLevel::from_ast(directive.level),
            targets: directive.targets.clone(),
        }
    }

    /// Reconstruct a semantic [`ScopedPolicyDirective`].
    #[must_use]
    pub fn to_semantic(&self) -> ScopedPolicyDirective {
        ScopedPolicyDirective {
            scope_span: Span::new(self.scope_span.start, self.scope_span.end),
            level: self.level.to_ast(),
            targets: self.targets.clone(),
        }
    }

    fn validate(&self) -> Result<(), StoreContractError> {
        if self.scope_span.start > self.scope_span.end {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "scoped policy span start {} exceeds end {}",
                    self.scope_span.start, self.scope_span.end
                ),
            });
        }
        if self.targets.is_empty() {
            return Err(StoreContractError::InvalidIdentity {
                field: "diagnostic_replay.scoped_policy.targets",
                detail: "must contain at least one target selector".to_owned(),
            });
        }
        for target in &self.targets {
            validate_non_empty_field("diagnostic_replay.scoped_policy.target", target)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&self.scope_span.start.to_be_bytes());
        hasher.update(&self.scope_span.end.to_be_bytes());
        hasher.update(&[self.level.tag_byte()]);
        hasher.update(&(self.targets.len() as u64).to_be_bytes());
        for target in &self.targets {
            hash_len_prefixed_str(hasher, target);
        }
    }
}

/// Recorded `@ faber deprecated` body-span and policy fingerprint for one module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedDeprecationState {
    /// Byte spans of declarations marked `@ faber deprecated` in this module.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deprecated_body_spans: Vec<CachedDiagnosticSpan>,
    /// Whether this module declares or references any `@ faber deprecated` item.
    pub has_deprecated_declarations: bool,
    /// Domain-separated SHA-256 over edition, body spans, and deprecation flag.
    pub policy_digest: Sha256Hex,
}

impl RecordedDeprecationState {
    /// Construct a validated deprecation state with its computed digest.
    #[must_use]
    pub fn build(
        edition: &str,
        mut deprecated_body_spans: Vec<CachedDiagnosticSpan>,
        has_deprecated_declarations: bool,
    ) -> Self {
        deprecated_body_spans.sort();
        deprecated_body_spans.dedup();
        let policy_digest =
            deprecation_policy_digest(edition, &deprecated_body_spans, has_deprecated_declarations);
        Self {
            deprecated_body_spans,
            has_deprecated_declarations,
            policy_digest,
        }
    }

    fn validate(&self, edition: &str) -> Result<(), StoreContractError> {
        self.policy_digest
            .validate("diagnostic_replay.deprecation.policy_digest")?;
        for span in &self.deprecated_body_spans {
            if span.start > span.end {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!(
                        "deprecated body span start {} exceeds end {}",
                        span.start, span.end
                    ),
                });
            }
        }
        let expected = deprecation_policy_digest(
            edition,
            &self.deprecated_body_spans,
            self.has_deprecated_declarations,
        );
        if self.policy_digest != expected {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "deprecation policy_digest mismatch: stored `{}`, expected `{expected}`",
                    self.policy_digest
                ),
            });
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&[u8::from(self.has_deprecated_declarations)]);
        hasher.update(&(self.deprecated_body_spans.len() as u64).to_be_bytes());
        for span in &self.deprecated_body_spans {
            hasher.update(&span.start.to_be_bytes());
            hasher.update(&span.end.to_be_bytes());
        }
        hash_len_prefixed_str(hasher, self.policy_digest.as_str());
    }
}

/// Snapshot of diagnostic policy and lint budgets relevant to diagnostic replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticReplayPolicy {
    /// Active Faber language edition name.
    pub edition: String,
    /// Whether `--deny-warnings` is active.
    pub deny_warnings: bool,
    /// Whether `--deny-deprecated` is active.
    pub deny_deprecated: bool,
    /// Ordered diagnostic selector rules preserving precedence order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<DiagnosticPolicyRule>,
    /// Optional non-error diagnostic cap.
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
}

impl DiagnosticReplayPolicy {
    /// Capture directly from a driver [`Config`].
    #[must_use]
    pub fn from_config(config: &Config) -> Self {
        let policy = &config.diagnostic_policy;
        Self {
            edition: config.edition.name().to_owned(),
            deny_warnings: policy.deny_warnings,
            deny_deprecated: policy.deny_deprecated,
            rules: policy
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
                .collect(),
            cap: match policy.cap {
                None => DiagnosticCapPolicy::None,
                Some(CapLevel::Allow) => DiagnosticCapPolicy::Allow,
                Some(CapLevel::Warn) => DiagnosticCapPolicy::Warn,
            },
            complexity_budget: config.complexity_budget,
            kernel_complexity_budget: config.kernel_complexity_budget,
            header_comment_budget: config.header_comment_budget,
        }
    }

    /// Return `true` when this policy can suppress non-error diagnostics.
    #[must_use]
    pub fn may_suppress(&self) -> bool {
        self.cap == DiagnosticCapPolicy::Allow
            || self
                .rules
                .iter()
                .any(|rule| rule.level == DiagnosticLevelPolicy::Allow)
    }

    /// Return `true` when all lint emission budgets agree with `other`.
    #[must_use]
    pub fn lint_budgets_match(&self, other: &Self) -> bool {
        self.complexity_budget == other.complexity_budget
            && self.kernel_complexity_budget == other.kernel_complexity_budget
            && self.header_comment_budget == other.header_comment_budget
    }

    /// Reconstruct a live [`DiagnosticPolicy`], failing closed on malformed selectors.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticReplayMissReason::PolicyMismatchUnprovable`] when a rule carries an
    /// empty selector or one containing NUL.
    pub fn to_driver_policy(&self) -> Result<DiagnosticPolicy, DiagnosticReplayMissReason> {
        let mut rules = Vec::with_capacity(self.rules.len());
        for rule in &self.rules {
            if rule.selector.is_empty() || rule.selector.contains('\0') {
                return Err(DiagnosticReplayMissReason::PolicyMismatchUnprovable {
                    detail: format!("invalid diagnostic policy selector `{}`", rule.selector),
                });
            }
            let selector = if rule.selector == "warnings" {
                DiagnosticSelector::Warnings
            } else {
                DiagnosticSelector::from_raw(&rule.selector)
            };
            let level = match rule.level {
                DiagnosticLevelPolicy::Allow => DiagnosticLevel::Allow,
                DiagnosticLevelPolicy::Warn => DiagnosticLevel::Warn,
                DiagnosticLevelPolicy::Deny => DiagnosticLevel::Deny,
            };
            rules.push(DiagnosticRule::new(selector, level));
        }
        let cap = match self.cap {
            DiagnosticCapPolicy::None => None,
            DiagnosticCapPolicy::Allow => Some(CapLevel::Allow),
            DiagnosticCapPolicy::Warn => Some(CapLevel::Warn),
        };
        Ok(DiagnosticPolicy {
            deny_warnings: self.deny_warnings,
            deny_deprecated: self.deny_deprecated,
            rules,
            cap,
        })
    }

    fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("diagnostic_replay.policy.edition", &self.edition)?;
        for rule in &self.rules {
            validate_non_empty_field("diagnostic_replay.policy.rule.selector", &rule.selector)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.edition);
        hasher.update(&[
            u8::from(self.deny_warnings),
            u8::from(self.deny_deprecated),
            cap_tag_byte(self.cap),
        ]);
        hasher.update(&(self.rules.len() as u64).to_be_bytes());
        for rule in &self.rules {
            hash_len_prefixed_str(hasher, &rule.selector);
            hasher.update(&[level_tag_byte(rule.level)]);
        }
        hash_opt_u32(hasher, self.complexity_budget);
        hash_opt_u32(hasher, self.kernel_complexity_budget);
        hash_opt_u32(hasher, self.header_comment_budget);
    }
}

/// Owned named diagnostic argument persisted inside [`ReplayedDiagnosticFact`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticReplayArg {
    /// Static catalog argument key.
    pub name: String,
    /// Structured argument value (language-neutral data, never pre-rendered prose).
    pub value: String,
}

impl DiagnosticReplayArg {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.name);
        hash_len_prefixed_str(hasher, &self.value);
    }
}

/// Structured, locale-independent diagnostic identity and original source coordinates.
///
/// For catalogued diagnostics (`is_envelope == false`), rendered English/Latin prose is never
/// stored; message and help text are always rendered through the active [`LocalePack`] on replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayedDiagnosticFact {
    /// Original emission order index (strictly increasing within a record).
    pub order_index: u32,
    /// Compilation stage owning this diagnostic.
    pub stage: DiagnosticStage,
    /// Compiler phase label.
    pub phase: DiagnosticPhase,
    /// Optional central-registry diagnostic ID code (for example `"W0008"` or `"I0009"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_id: Option<String>,
    /// Optional catalog code string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Optional typed semantic / parse / lex error kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<PhaseErrorKind>,
    /// Pre-policy baseline severity used when re-evaluating under a new lint policy.
    pub baseline_severity: ReplayedSeverity,
    /// Post-policy severity observed under the producer's policy.
    pub producer_severity: ReplayedSeverity,
    /// Ordered structured arguments supplied to locale templates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<DiagnosticReplayArg>,
    /// Source file display label carried on [`Diagnostic::file`].
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub file: String,
    /// Normalized package-relative source path when the diagnostic belongs to a tracked module.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    /// Exact original byte range in the owning source buffer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<CachedDiagnosticSpan>,
    /// Original one-based start line number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// Original one-based start column number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<u32>,
    /// Original one-based end line number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u32>,
    /// Original one-based end column number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_column: Option<u32>,
    /// Whether this diagnostic belongs to a deprecation entry (`entry.deprecation.is_some()`).
    pub is_deprecation: bool,
    /// Whether this diagnostic is an uncatalogued envelope/tool diagnostic lacking a template row.
    pub is_envelope: bool,
    /// Base message stored **only** when `is_envelope == true` (never for catalogued prose).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub envelope_message: Option<String>,
    /// Base help stored **only** when `is_envelope == true` (never for catalogued prose).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub envelope_help: Option<String>,
    /// Whether the original diagnostic carried structured source edits (`Diagnostic::fixes`).
    pub has_fixes: bool,
}

impl ReplayedDiagnosticFact {
    /// Capture structured identity and original coordinates from a live [`Diagnostic`].
    ///
    /// Pass `baseline_severity` as the pre-policy severity whenever known (falling back to
    /// `diagnostic.severity` for diagnostics captured before policy application).
    #[must_use]
    pub fn from_diagnostic(
        order_index: u32,
        stage: DiagnosticStage,
        diagnostic: &Diagnostic,
        baseline_severity: Severity,
        source_path: Option<String>,
        source_text: Option<&str>,
    ) -> Self {
        let diag_id = diagnostic.diagnostic_id();
        let is_deprecation = diag_id.and_then(|id| id.deprecation()).is_some();
        let is_envelope = is_envelope_diagnostic(diagnostic);
        let (line, column, end_line, end_column) = match (diagnostic.span, source_text) {
            (Some(span), Some(text)) => {
                let (sl, sc) = compute_line_col_1based(text, span.start);
                let (el, ec) = compute_line_col_1based(text, span.end);
                (
                    Some(diagnostic.line.unwrap_or(sl)),
                    Some(sc),
                    Some(el),
                    Some(ec),
                )
            }
            _ => (diagnostic.line, None, None, None),
        };
        Self {
            order_index,
            stage,
            phase: diagnostic.phase,
            diagnostic_id: diag_id.map(|id| id.to_string()),
            code: diagnostic.code.map(str::to_owned),
            error_kind: diagnostic.error_kind,
            baseline_severity: ReplayedSeverity::from_severity(baseline_severity),
            producer_severity: ReplayedSeverity::from_severity(diagnostic.severity),
            args: diagnostic
                .args
                .iter()
                .map(|arg| DiagnosticReplayArg {
                    name: arg.name.to_owned(),
                    value: arg.value.clone(),
                })
                .collect(),
            file: diagnostic.file.clone(),
            source_path,
            span: diagnostic.span.map(|span| CachedDiagnosticSpan {
                start: span.start,
                end: span.end,
            }),
            line,
            column,
            end_line,
            end_column,
            is_deprecation,
            is_envelope,
            envelope_message: if is_envelope {
                Some(diagnostic.message.clone())
            } else {
                None
            },
            envelope_help: if is_envelope {
                diagnostic.help.clone()
            } else {
                None
            },
            has_fixes: !diagnostic.fixes.is_empty(),
        }
    }

    /// Strictly validate this diagnostic's recorded byte span and line/column coordinates against
    /// `live_source`.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticReplayMissReason::CoordinateMismatch`] if any offset is out of bounds,
    /// splits a UTF-8 character boundary, or disagrees with the recorded line/column coordinates.
    pub fn verify_coordinates(&self, live_source: &str) -> Result<(), DiagnosticReplayMissReason> {
        let source_label = self
            .source_path
            .as_deref()
            .unwrap_or(self.file.as_str())
            .to_owned();
        let Some(span) = self.span else {
            return Ok(());
        };
        if span.start > span.end {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!(
                    "diagnostic span start {} exceeds end {}",
                    span.start, span.end
                ),
            });
        }
        let Ok(start_usize) = usize::try_from(span.start) else {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!("span start {} exceeds addressable length", span.start),
            });
        };
        let Ok(end_usize) = usize::try_from(span.end) else {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!("span end {} exceeds addressable length", span.end),
            });
        };
        if end_usize > live_source.len() {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!(
                    "diagnostic span {}..{} exceeds live source length {}",
                    span.start,
                    span.end,
                    live_source.len()
                ),
            });
        }
        if !live_source.is_char_boundary(start_usize) || !live_source.is_char_boundary(end_usize) {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!(
                    "diagnostic span {}..{} splits a UTF-8 character boundary",
                    span.start, span.end
                ),
            });
        }
        let (actual_line, actual_col) = compute_line_col_1based(live_source, span.start);
        let (actual_end_line, actual_end_col) = compute_line_col_1based(live_source, span.end);
        if let Some(expected_line) = self.line
            && expected_line != actual_line
        {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!(
                    "line mismatch at byte {}: cached {expected_line}, live {actual_line}",
                    span.start
                ),
            });
        }
        if let Some(expected_col) = self.column
            && expected_col != actual_col
        {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!(
                    "column mismatch at byte {}: cached {expected_col}, live {actual_col}",
                    span.start
                ),
            });
        }
        if let Some(expected_end_line) = self.end_line
            && expected_end_line != actual_end_line
        {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!(
                    "end line mismatch at byte {}: cached {expected_end_line}, live {actual_end_line}",
                    span.end
                ),
            });
        }
        if let Some(expected_end_col) = self.end_column
            && expected_end_col != actual_end_col
        {
            return Err(DiagnosticReplayMissReason::CoordinateMismatch {
                source_path: source_label,
                detail: format!(
                    "end column mismatch at byte {}: cached {expected_end_col}, live {actual_end_col}",
                    span.end
                ),
            });
        }
        Ok(())
    }

    /// Reconstruct a real [`Diagnostic`] carrying structured identity and live source context,
    /// without relying on cached English/Latin prose.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticReplayMissReason`] if the diagnostic ID, catalog code, or an argument
    /// name cannot be reconstructed safely.
    pub fn reconstruct_diagnostic(
        &self,
        severity: Severity,
        live_source: Option<&str>,
    ) -> Result<Diagnostic, DiagnosticReplayMissReason> {
        let message = if self.is_envelope {
            self.envelope_message.clone().unwrap_or_default()
        } else {
            String::new()
        };
        let mut diag = Diagnostic::new(severity, message).with_phase(self.phase);
        if let Some(id_text) = &self.diagnostic_id {
            let Some(id) = DiagnosticId::from_code(id_text) else {
                return Err(DiagnosticReplayMissReason::UnreconstructableDiagnostic {
                    detail: format!("unknown diagnostic_id `{id_text}`"),
                });
            };
            diag = diag.with_id(id);
            if self.code.is_none() {
                diag = diag.with_code(id.code());
            }
        }
        if let Some(code_text) = &self.code {
            let static_code = if let Some(id) = diag.diagnostic_id()
                && id.code() == code_text.as_str()
            {
                id.code()
            } else if let Some(entry) = lookup_by_code(code_text) {
                entry.code
            } else {
                return Err(DiagnosticReplayMissReason::UnreconstructableDiagnostic {
                    detail: format!("unknown diagnostic code `{code_text}`"),
                });
            };
            diag = diag.with_code(static_code);
        }
        if let Some(kind) = self.error_kind {
            diag.error_kind = Some(kind);
        }
        let mut args = Vec::with_capacity(self.args.len());
        for arg in &self.args {
            let Some(static_name) = resolve_static_arg_name(&arg.name) else {
                return Err(DiagnosticReplayMissReason::UnreconstructableArg {
                    name: arg.name.clone(),
                });
            };
            args.push(DiagnosticArg::new(static_name, arg.value.clone()));
        }
        diag.args = args;
        diag.file.clone_from(&self.file);
        if self.is_envelope {
            diag.help.clone_from(&self.envelope_help);
        }
        if let Some(span) = self.span {
            let live_span = Span::new(span.start, span.end);
            diag = diag.with_span(live_span);
            if let Some(source) = live_source {
                diag = diag.with_source_context(&self.file, source, live_span);
            } else {
                diag.line = self.line;
            }
        } else {
            diag.line = self.line;
        }
        Ok(diag)
    }

    fn validate(&self) -> Result<(), StoreContractError> {
        if let Some(path) = &self.source_path {
            validate_normalized_source_path("diagnostic_replay.diagnostic.source_path", path)?;
        }
        if let Some(span) = self.span
            && span.start > span.end
        {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "diagnostic #{} span start {} exceeds end {}",
                    self.order_index, span.start, span.end
                ),
            });
        }
        if !self.is_envelope && (self.envelope_message.is_some() || self.envelope_help.is_some()) {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "catalogued diagnostic #{} must not persist rendered prose",
                    self.order_index
                ),
            });
        }
        for arg in &self.args {
            validate_non_empty_field("diagnostic_replay.diagnostic.arg.name", &arg.name)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&self.order_index.to_be_bytes());
        hasher.update(&[
            self.stage.tag_byte(),
            phase_tag_byte(self.phase),
            self.baseline_severity.tag_byte(),
            self.producer_severity.tag_byte(),
            u8::from(self.is_deprecation),
            u8::from(self.is_envelope),
            u8::from(self.has_fixes),
        ]);
        hash_opt_str(hasher, self.diagnostic_id.as_deref());
        hash_opt_str(hasher, self.code.as_deref());
        let kind_json = self
            .error_kind
            .and_then(|kind| serde_json::to_string(&kind).ok());
        hash_opt_str(hasher, kind_json.as_deref());
        hasher.update(&(self.args.len() as u64).to_be_bytes());
        for arg in &self.args {
            arg.hash_into(hasher);
        }
        hash_len_prefixed_str(hasher, &self.file);
        hash_opt_str(hasher, self.source_path.as_deref());
        match self.span {
            Some(span) => {
                hasher.update(&[1]);
                hasher.update(&span.start.to_be_bytes());
                hasher.update(&span.end.to_be_bytes());
            }
            None => hasher.update(&[0]),
        }
        hash_opt_u32(hasher, self.line);
        hash_opt_u32(hasher, self.column);
        hash_opt_u32(hasher, self.end_line);
        hash_opt_u32(hasher, self.end_column);
        hash_opt_str(hasher, self.envelope_message.as_deref());
        hash_opt_str(hasher, self.envelope_help.as_deref());
    }
}

/// Per-module diagnostic source/scope/deprecation state kept outside normalized semantic digests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleDiagnosticState {
    /// Normalized package-relative source path.
    pub source_path: String,
    /// Exact SHA-256 digest of the raw source bytes when diagnostics were captured.
    pub source_sha256: Sha256Hex,
    /// Scoped `@ faber allow/warn/deny(...)` directives in discovery order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scoped_policies: Vec<RecordedScopedPolicy>,
    /// Deprecation body spans and policy digest for this module.
    pub deprecation: RecordedDeprecationState,
}

impl ModuleDiagnosticState {
    fn validate(&self, edition: &str) -> Result<(), StoreContractError> {
        validate_normalized_source_path("diagnostic_replay.module.source_path", &self.source_path)?;
        self.source_sha256
            .validate("diagnostic_replay.module.source_sha256")?;
        for scope in &self.scoped_policies {
            scope.validate()?;
        }
        self.deprecation.validate(edition)
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.source_path);
        hash_len_prefixed_str(hasher, self.source_sha256.as_str());
        hasher.update(&(self.scoped_policies.len() as u64).to_be_bytes());
        for scope in &self.scoped_policies {
            scope.hash_into(hasher);
        }
        self.deprecation.hash_into(hasher);
    }
}

/// Provider failure and untracked dependency state recorded alongside diagnostic facts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderFailureState {
    /// Normalized source paths of provider modules that failed analysis.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub failed_provider_paths: BTreeSet<String>,
    /// Normalized source paths of dependent modules suppressed due to a failed provider.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub suppressed_dependent_paths: BTreeSet<String>,
    /// Whether any untracked dependency or file read was observed.
    pub untracked_dependencies_observed: bool,
    /// Optional detail describing the observed untracked dependency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub untracked_detail: Option<String>,
}

impl ProviderFailureState {
    /// Clean state with zero provider failures and zero untracked dependencies.
    #[must_use]
    pub const fn clean() -> Self {
        Self {
            failed_provider_paths: BTreeSet::new(),
            suppressed_dependent_paths: BTreeSet::new(),
            untracked_dependencies_observed: false,
            untracked_detail: None,
        }
    }

    /// Return `true` when any provider failed or any dependent module was suppressed.
    #[must_use]
    pub fn has_failures(&self) -> bool {
        !self.failed_provider_paths.is_empty() || !self.suppressed_dependent_paths.is_empty()
    }

    fn validate(&self) -> Result<(), StoreContractError> {
        for path in &self.failed_provider_paths {
            validate_normalized_source_path("diagnostic_replay.failed_provider_path", path)?;
        }
        for path in &self.suppressed_dependent_paths {
            validate_normalized_source_path("diagnostic_replay.suppressed_dependent_path", path)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hasher.update(&(self.failed_provider_paths.len() as u64).to_be_bytes());
        for path in &self.failed_provider_paths {
            hash_len_prefixed_str(hasher, path);
        }
        hasher.update(&(self.suppressed_dependent_paths.len() as u64).to_be_bytes());
        for path in &self.suppressed_dependent_paths {
            hash_len_prefixed_str(hasher, path);
        }
        hasher.update(&[u8::from(self.untracked_dependencies_observed)]);
        hash_opt_str(hasher, self.untracked_detail.as_deref());
    }
}

/// Complete, integrity-bound record of structured diagnostics and coordinate/policy facts.
///
/// Stored separately from normalized semantic summaries so line shifts preserve semantic digests
/// while warning-bearing cache hits strictly validate source coordinates, policy, deprecation
/// state, suppression completeness, and provider health before replaying.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticReplayRecord {
    /// Contract schema version; must equal [`DIAGNOSTIC_REPLAY_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Diagnostic policy and lint budgets active during capture.
    pub producer_policy: DiagnosticReplayPolicy,
    /// Whether lexical scopes apply to all diagnostics or only `DeprecatedApiUse`.
    pub policy_scope_mode: DiagnosticPolicyScopeMode,
    /// Whether **all** pre-policy diagnostics (including suppressed ones) are preserved here.
    ///
    /// When `false`, replay always misses fail-closed with
    /// [`DiagnosticReplayMissReason::SuppressedFactsIncomplete`].
    pub suppressed_facts_complete: bool,
    /// Count of diagnostics suppressed during the producer run.
    pub producer_suppressed_count: u64,
    /// Per-module source digests, scoped directives, and deprecation body spans.
    pub modules: BTreeMap<String, ModuleDiagnosticState>,
    /// Provider failure and untracked-dependency state observed during capture.
    pub provider_failures: ProviderFailureState,
    /// Ordered structured diagnostic facts (never pre-rendered prose for catalogued items).
    pub diagnostics: Vec<ReplayedDiagnosticFact>,
    /// Domain-separated SHA-256 digest binding every field above.
    pub record_digest: Sha256Hex,
}

impl DiagnosticReplayRecord {
    /// Construct and validate a [`DiagnosticReplayRecord`] with a computed `record_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if any field fails structural validation.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        producer_policy: DiagnosticReplayPolicy,
        policy_scope_mode: DiagnosticPolicyScopeMode,
        suppressed_facts_complete: bool,
        producer_suppressed_count: u64,
        modules: BTreeMap<String, ModuleDiagnosticState>,
        provider_failures: ProviderFailureState,
        diagnostics: Vec<ReplayedDiagnosticFact>,
    ) -> Result<Self, StoreContractError> {
        let mut record = Self {
            schema_version: DIAGNOSTIC_REPLAY_SCHEMA_VERSION,
            producer_policy,
            policy_scope_mode,
            suppressed_facts_complete,
            producer_suppressed_count,
            modules,
            provider_failures,
            diagnostics,
            record_digest: Sha256Hex::of_bytes(b""),
        };
        record.record_digest = record.compute_digest();
        record.validate()?;
        Ok(record)
    }

    /// Compute the deterministic domain-separated SHA-256 digest over all fields except
    /// `record_digest`.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(DIAGNOSTIC_REPLAY_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        self.producer_policy.hash_into(&mut hasher);
        hasher.update(&[
            self.policy_scope_mode.tag_byte(),
            u8::from(self.suppressed_facts_complete),
        ]);
        hasher.update(&self.producer_suppressed_count.to_be_bytes());
        hasher.update(&(self.modules.len() as u64).to_be_bytes());
        for (key, state) in &self.modules {
            hash_len_prefixed_str(&mut hasher, key);
            state.hash_into(&mut hasher);
        }
        self.provider_failures.hash_into(&mut hasher);
        hasher.update(&(self.diagnostics.len() as u64).to_be_bytes());
        for fact in &self.diagnostics {
            fact.hash_into(&mut hasher);
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate schema version, nested invariants, module map keys, ordering, and digest.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] on the first invariant violation.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != DIAGNOSTIC_REPLAY_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: DIAGNOSTIC_REPLAY_SCHEMA_VERSION,
            });
        }
        self.producer_policy.validate()?;
        for (key, state) in &self.modules {
            validate_normalized_source_path("diagnostic_replay.modules.key", key)?;
            if key != &state.source_path {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!(
                        "module map key `{key}` does not match state.source_path `{}`",
                        state.source_path
                    ),
                });
            }
            state.validate(&self.producer_policy.edition)?;
        }
        self.provider_failures.validate()?;
        let mut prev_order: Option<u32> = None;
        for fact in &self.diagnostics {
            fact.validate()?;
            if let Some(prev) = prev_order
                && fact.order_index <= prev
            {
                return Err(StoreContractError::InvalidManifest {
                    detail: format!(
                        "diagnostic order_index {} is not strictly increasing after {prev}",
                        fact.order_index
                    ),
                });
            }
            prev_order = Some(fact.order_index);
        }
        self.record_digest
            .validate("diagnostic_replay.record_digest")?;
        let expected = self.compute_digest();
        if self.record_digest != expected {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "diagnostic replay record_digest mismatch: stored `{}`, expected `{expected}`",
                    self.record_digest
                ),
            });
        }
        Ok(())
    }

    /// Serialize this record to deterministic canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, StoreContractError> {
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Deserialize and strictly validate a canonical JSON [`DiagnosticReplayRecord`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if decoding, schema version, invariants, or digest fail.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let record: Self =
            serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        record.validate()?;
        Ok(record)
    }

    /// Count of recorded diagnostics with `producer_severity == Warning`.
    #[must_use]
    pub fn warning_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|fact| fact.producer_severity == ReplayedSeverity::Warning)
            .count()
    }

    /// Count of recorded diagnostics with `producer_severity == Error`.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|fact| fact.producer_severity == ReplayedSeverity::Error)
            .count()
    }

    /// Count of recorded diagnostics with `producer_severity == Info`.
    #[must_use]
    pub fn info_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|fact| fact.producer_severity == ReplayedSeverity::Info)
            .count()
    }

    /// Return `true` when this record carries at least one warning or advisory diagnostic.
    #[must_use]
    pub fn is_warning_bearing(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|fact| fact.producer_severity != ReplayedSeverity::Error)
    }
}

/// Live request inputs checked against a cached [`DiagnosticReplayRecord`].
pub struct DiagnosticReplayRequest<'a> {
    /// Active diagnostic policy and lint budgets for the current run.
    pub live_policy: &'a DiagnosticReplayPolicy,
    /// Current on-disk raw source text keyed by normalized package-relative source path.
    pub live_sources: &'a BTreeMap<String, String>,
    /// Current provider failure and untracked-dependency state.
    pub live_provider_failures: &'a ProviderFailureState,
    /// Optional live per-module deprecation state (verified when supplied).
    pub live_deprecation_states: Option<&'a BTreeMap<String, RecordedDeprecationState>>,
    /// Optional live per-module scoped policy directives (verified when supplied).
    pub live_scoped_policies: Option<&'a BTreeMap<String, Vec<RecordedScopedPolicy>>>,
    /// When `true`, diagnostics carrying structured fixes miss fail-closed because fixes are not
    /// replayed from this record.
    pub require_fix_preservation: bool,
}

/// Deterministic, typed reason why a warning-bearing diagnostic replay hit was refused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum DiagnosticReplayMissReason {
    /// Record schema version does not match [`DIAGNOSTIC_REPLAY_SCHEMA_VERSION`].
    UnsupportedSchemaVersion {
        /// Expected schema version.
        expected: u32,
        /// Observed schema version.
        found: u32,
    },
    /// Record digest did not match its recomputed digest.
    DigestMismatch {
        /// Expected recomputed digest.
        expected: Sha256Hex,
        /// Stored digest found on the record.
        found: Sha256Hex,
    },
    /// Record failed structural contract validation.
    InvalidRecord {
        /// Human-readable validation error.
        detail: String,
    },
    /// Untracked dependencies or reads were observed in either the cached or live run.
    UntrackedDependencies {
        /// Human-readable explanation.
        detail: String,
    },
    /// One or more providers failed (or dependents were suppressed), so cold analysis must run.
    ProviderFailed {
        /// Normalized paths of failed providers.
        failed_providers: Vec<String>,
        /// Normalized paths of suppressed dependent modules.
        suppressed_dependents: Vec<String>,
    },
    /// Producer suppressed diagnostics without preserving the complete pre-policy fact stream.
    SuppressedFactsIncomplete {
        /// Human-readable explanation.
        detail: String,
    },
    /// Active Faber language edition differs from the cached edition.
    EditionMismatch {
        /// Edition stored in the cached record.
        cached: String,
        /// Edition active in the live run.
        live: String,
    },
    /// One or more lint emission budgets differ from the cached record.
    LintBudgetMismatch {
        /// Human-readable difference summary.
        detail: String,
    },
    /// Tracked module source-path set differs between cached record and live sources.
    ModuleSetMismatch {
        /// Human-readable difference summary.
        detail: String,
    },
    /// Raw source bytes changed, invalidating recorded byte spans / line coordinates without a
    /// provable span mapping.
    SourceCoordinatesShifted {
        /// Normalized source path that shifted.
        source_path: String,
        /// SHA-256 recorded at capture time.
        expected_sha256: Sha256Hex,
        /// SHA-256 computed over the live source buffer.
        found_sha256: Sha256Hex,
    },
    /// Recorded span or line/column coordinates disagreed with the live source buffer.
    CoordinateMismatch {
        /// Source path owning the mismatched diagnostic.
        source_path: String,
        /// Human-readable coordinate mismatch description.
        detail: String,
    },
    /// `@ faber deprecated` state or body spans changed between capture and replay.
    DeprecationStateChanged {
        /// Normalized source path whose deprecation state changed.
        source_path: String,
        /// Human-readable description.
        detail: String,
    },
    /// Scoped `@ faber allow/warn/deny(...)` directives changed between capture and replay.
    ScopedPolicyChanged {
        /// Normalized source path whose scoped directives changed.
        source_path: String,
        /// Human-readable description.
        detail: String,
    },
    /// Diagnostic policy could not be evaluated deterministically.
    PolicyMismatchUnprovable {
        /// Human-readable explanation.
        detail: String,
    },
    /// Stored diagnostic ID or code could not be resolved against the active registry.
    UnreconstructableDiagnostic {
        /// Human-readable explanation.
        detail: String,
    },
    /// Stored diagnostic argument key was not in the static known-key table.
    UnreconstructableArg {
        /// Unknown argument key name.
        name: String,
    },
    /// Caller requires structured fixes and the cached diagnostic carried fixes not persisted here.
    FixesNotPreserved {
        /// Source path owning the diagnostic with unpreserved fixes.
        source_path: String,
    },
    /// Rendering reconstructed diagnostics under the current [`LocalePack`] failed.
    LocaleRenderFailed {
        /// Human-readable rendering failure detail.
        detail: String,
    },
}

impl fmt::Display for DiagnosticReplayMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion { expected, found } => write!(
                f,
                "unsupported diagnostic replay schema version {found} (expected {expected})"
            ),
            Self::DigestMismatch { expected, found } => write!(
                f,
                "diagnostic replay digest mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::InvalidRecord { detail } => {
                write!(f, "invalid diagnostic replay record: {detail}")
            }
            Self::UntrackedDependencies { detail } => {
                write!(f, "untracked dependencies observed: {detail}")
            }
            Self::ProviderFailed {
                failed_providers,
                suppressed_dependents,
            } => write!(
                f,
                "provider failure prevents replay (failed: [{}], suppressed dependents: [{}])",
                failed_providers.join(", "),
                suppressed_dependents.join(", ")
            ),
            Self::SuppressedFactsIncomplete { detail } => {
                write!(f, "suppressed diagnostic facts incomplete: {detail}")
            }
            Self::EditionMismatch { cached, live } => {
                write!(f, "edition mismatch: cached `{cached}`, live `{live}`")
            }
            Self::LintBudgetMismatch { detail } => {
                write!(f, "lint budget mismatch: {detail}")
            }
            Self::ModuleSetMismatch { detail } => {
                write!(f, "module set mismatch: {detail}")
            }
            Self::SourceCoordinatesShifted {
                source_path,
                expected_sha256,
                found_sha256,
            } => write!(
                f,
                "source coordinates shifted for `{source_path}`: cached `{expected_sha256}`, live `{found_sha256}`"
            ),
            Self::CoordinateMismatch {
                source_path,
                detail,
            } => write!(
                f,
                "diagnostic coordinate mismatch in `{source_path}`: {detail}"
            ),
            Self::DeprecationStateChanged {
                source_path,
                detail,
            } => write!(f, "deprecation state changed in `{source_path}`: {detail}"),
            Self::ScopedPolicyChanged {
                source_path,
                detail,
            } => write!(
                f,
                "scoped diagnostic policy changed in `{source_path}`: {detail}"
            ),
            Self::PolicyMismatchUnprovable { detail } => {
                write!(f, "diagnostic policy evaluation unprovable: {detail}")
            }
            Self::UnreconstructableDiagnostic { detail } => {
                write!(f, "unreconstructable diagnostic fact: {detail}")
            }
            Self::UnreconstructableArg { name } => {
                write!(f, "unknown diagnostic argument key `{name}`")
            }
            Self::FixesNotPreserved { source_path } => write!(
                f,
                "diagnostic fixes not preserved in replay record for `{source_path}`"
            ),
            Self::LocaleRenderFailed { detail } => {
                write!(f, "diagnostic locale rendering failed: {detail}")
            }
        }
    }
}

/// Eligibility verdict for admitting a warning-bearing cached hit via structured diagnostic replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DiagnosticReplayEligibility {
    /// Every diagnostic fact, coordinate, policy rule, and suppression precondition was proven.
    Eligible {
        /// Validated digest of the replay record.
        record_digest: Sha256Hex,
        /// Surviving diagnostics after evaluating the live policy.
        diagnostic_count: usize,
        /// Surviving warning-severity diagnostics.
        warning_count: usize,
        /// Surviving error-severity diagnostics (including promoted warnings).
        error_count: usize,
        /// Diagnostics suppressed under the live policy.
        suppressed_count: usize,
    },
    /// Replay was refused fail-closed; fall back to cold analysis.
    Miss(Vec<DiagnosticReplayMissReason>),
}

impl DiagnosticReplayEligibility {
    /// Return `true` when the warning-bearing hit is eligible for exact replay.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible { .. })
    }

    /// Borrow all reported miss reasons (empty when eligible).
    #[must_use]
    pub fn miss_reasons(&self) -> &[DiagnosticReplayMissReason] {
        match self {
            Self::Eligible { .. } => &[],
            Self::Miss(reasons) => reasons,
        }
    }
}

/// Freshly rendered diagnostic output produced under the **current** [`LocalePack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedReplayedDiagnostic {
    /// Output of `render_plain_with_pack`.
    pub plain: String,
    /// Output of `render_expanded_with_pack`.
    pub expanded: String,
    /// Output of `render_message_with_pack`.
    pub message: String,
}

/// Successful diagnostic replay result containing reconstructed diagnostics and live-locale text.
#[derive(Debug, Clone)]
pub struct DiagnosticReplayHit {
    /// Validated digest of the replay record used for this hit.
    pub record_digest: Sha256Hex,
    /// Reconstructed diagnostics in exact original order after applying live policy.
    pub diagnostics: Vec<Diagnostic>,
    /// Diagnostics rendered under the active [`LocalePack`] (empty when no pack was supplied).
    pub rendered: Vec<RenderedReplayedDiagnostic>,
    /// Surviving error-severity count (including warnings promoted by `deny-warnings` / `--deny`).
    pub error_count: usize,
    /// Surviving warning-severity count.
    pub warning_count: usize,
    /// Surviving info-severity count.
    pub info_count: usize,
    /// Count of diagnostics suppressed by the live policy.
    pub suppressed_count: usize,
    /// `true` when `error_count > 0`.
    pub has_errors: bool,
    /// `true` when `rendered` was populated using an explicit [`LocalePack`].
    pub locale_rendered: bool,
}

/// Outcome of attempting exact diagnostic replay for a warning-bearing cache hit.
#[derive(Debug, Clone)]
pub enum DiagnosticReplayOutcome {
    /// Replay succeeded with exact coordinates, policy severities, and live-locale rendering.
    Hit(DiagnosticReplayHit),
    /// Replay missed fail-closed; fall back to cold analysis.
    Miss(Vec<DiagnosticReplayMissReason>),
}

/// Evaluate whether a warning-bearing hit can be safely admitted under `request`.
#[must_use]
pub fn evaluate_warning_bearing_hit_eligibility(
    record: &DiagnosticReplayRecord,
    request: &DiagnosticReplayRequest<'_>,
) -> DiagnosticReplayEligibility {
    match replay_diagnostics_for_hit(record, request, None) {
        DiagnosticReplayOutcome::Hit(hit) => DiagnosticReplayEligibility::Eligible {
            record_digest: hit.record_digest,
            diagnostic_count: hit.diagnostics.len(),
            warning_count: hit.warning_count,
            error_count: hit.error_count,
            suppressed_count: hit.suppressed_count,
        },
        DiagnosticReplayOutcome::Miss(reasons) => DiagnosticReplayEligibility::Miss(reasons),
    }
}

/// Reconstruct, policy-evaluate, coordinate-check, and optionally render structured diagnostics
/// under the **current** [`LocalePack`].
///
/// Fails closed on any missing proof, coordinate shift, incomplete suppression record, provider
/// failure, untracked dependency, policy mismatch, or render error.
#[must_use]
pub fn replay_diagnostics_for_hit(
    record: &DiagnosticReplayRecord,
    request: &DiagnosticReplayRequest<'_>,
    locale_pack: Option<&LocalePack>,
) -> DiagnosticReplayOutcome {
    let mut reasons = Vec::new();
    validate_record_integrity(record, &mut reasons);
    check_provider_and_dependency_health(record, request, &mut reasons);
    check_suppression_completeness(record, &mut reasons);
    check_policy_compatibility(record, request.live_policy, &mut reasons);
    check_module_states(record, request, &mut reasons);

    if !reasons.is_empty() {
        return DiagnosticReplayOutcome::Miss(reasons);
    }

    let live_driver_policy = match request.live_policy.to_driver_policy() {
        Ok(policy) => policy,
        Err(reason) => return DiagnosticReplayOutcome::Miss(vec![reason]),
    };

    let scopes_by_module = build_semantic_scopes_map(record);
    let mut diagnostics = Vec::new();
    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    let mut suppressed_count = 0usize;

    for fact in &record.diagnostics {
        if request.require_fix_preservation && fact.has_fixes {
            let source_path = fact
                .source_path
                .clone()
                .unwrap_or_else(|| fact.file.clone());
            reasons.push(DiagnosticReplayMissReason::FixesNotPreserved { source_path });
            continue;
        }
        let live_source = fact
            .source_path
            .as_deref()
            .and_then(|path| request.live_sources.get(path).map(String::as_str));
        if let Some(source) = live_source
            && let Err(reason) = fact.verify_coordinates(source)
        {
            reasons.push(reason);
            continue;
        }
        let mut diag =
            match fact.reconstruct_diagnostic(fact.baseline_severity.to_severity(), live_source) {
                Ok(diag) => diag,
                Err(reason) => {
                    reasons.push(reason);
                    continue;
                }
            };
        let use_scopes = match record.policy_scope_mode {
            DiagnosticPolicyScopeMode::WithScopes => true,
            DiagnosticPolicyScopeMode::DeprecatedOnlyWithScopes => {
                diag.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse)
            }
        };
        let resolved_severity = if use_scopes {
            let scopes = fact
                .source_path
                .as_deref()
                .and_then(|path| scopes_by_module.get(path))
                .map_or(&[][..], Vec::as_slice);
            live_driver_policy.resolve_severity_with_scopes(&diag, scopes)
        } else {
            live_driver_policy.resolve_severity(&diag)
        };
        match resolved_severity {
            Some(severity) => {
                diag.severity = severity;
                match severity {
                    Severity::Error => error_count += 1,
                    Severity::Warning => warning_count += 1,
                    Severity::Info => info_count += 1,
                }
                diagnostics.push(diag);
            }
            None => {
                suppressed_count += 1;
            }
        }
    }

    if !reasons.is_empty() {
        return DiagnosticReplayOutcome::Miss(reasons);
    }

    let (rendered, locale_rendered) = match locale_pack {
        Some(pack) => match render_replayed_diagnostics_with_pack(&diagnostics, pack) {
            Ok(rendered) => (rendered, true),
            Err(reason) => return DiagnosticReplayOutcome::Miss(vec![reason]),
        },
        None => (Vec::new(), false),
    };

    DiagnosticReplayOutcome::Hit(DiagnosticReplayHit {
        record_digest: record.record_digest.clone(),
        diagnostics,
        rendered,
        error_count,
        warning_count,
        info_count,
        suppressed_count,
        has_errors: error_count > 0,
        locale_rendered,
    })
}

/// Render reconstructed diagnostics strictly through `pack` (current diagnostics locale).
///
/// # Errors
///
/// Returns [`DiagnosticReplayMissReason::LocaleRenderFailed`] if any template fails to render.
pub fn render_replayed_diagnostics_with_pack(
    diagnostics: &[Diagnostic],
    pack: &LocalePack,
) -> Result<Vec<RenderedReplayedDiagnostic>, DiagnosticReplayMissReason> {
    let mut rendered = Vec::with_capacity(diagnostics.len());
    for diag in diagnostics {
        let plain = render_plain_with_pack(diag, pack).map_err(|error| {
            DiagnosticReplayMissReason::LocaleRenderFailed {
                detail: error.to_string(),
            }
        })?;
        let expanded = render_expanded_with_pack(diag, pack).map_err(|error| {
            DiagnosticReplayMissReason::LocaleRenderFailed {
                detail: error.to_string(),
            }
        })?;
        let message = render_message_with_pack(diag, Some(pack));
        rendered.push(RenderedReplayedDiagnostic {
            plain,
            expanded,
            message,
        });
    }
    Ok(rendered)
}

/// Persist a validated [`DiagnosticReplayRecord`] as a content-addressed blob in `store`.
///
/// # Errors
///
/// Returns [`StoreContractError`] if validation, encoding, or blob publication fails.
pub fn publish_diagnostic_replay_blob(
    store: &BlobStore,
    record: &DiagnosticReplayRecord,
) -> Result<PayloadDigest, StoreContractError> {
    record.validate()?;
    let json = record.to_canonical_json()?;
    let (digest, _) = store
        .publish_bytes(json.as_bytes(), PayloadEncoding::CompactText)
        .map_err(|error| StoreContractError::InvalidEncoding {
            detail: format!("failed to publish diagnostic replay blob: {error}"),
        })?;
    Ok(digest)
}

/// Read, digest-verify, decode, and validate a persisted [`DiagnosticReplayRecord`] from `store`.
///
/// # Errors
///
/// Returns [`StoreContractError`] if the blob is missing, corrupt, or fails record validation.
pub fn load_diagnostic_replay_blob(
    store: &BlobStore,
    digest: &PayloadDigest,
) -> Result<DiagnosticReplayRecord, StoreContractError> {
    let bytes =
        match store
            .read_verified(digest)
            .map_err(|error| StoreContractError::InvalidEncoding {
                detail: format!("failed to read diagnostic replay blob: {error}"),
            })? {
            BlobReadOutcome::Hit(bytes) => bytes,
            BlobReadOutcome::Miss(reason) => {
                return Err(StoreContractError::InvalidEncoding {
                    detail: format!("diagnostic replay blob miss: {reason}"),
                });
            }
        };
    let text = String::from_utf8(bytes).map_err(|error| StoreContractError::InvalidEncoding {
        detail: format!("diagnostic replay blob is not valid UTF-8: {error}"),
    })?;
    DiagnosticReplayRecord::from_canonical_json(&text)
}

/// Compute one-based `(line, column)` coordinates matching `SourceFile::offset_to_line_col`.
#[must_use]
pub fn compute_line_col_1based(source: &str, byte_offset: u32) -> (u32, u32) {
    let target = usize::try_from(byte_offset)
        .unwrap_or(source.len())
        .min(source.len());
    let mut line = 1u32;
    let mut line_start = 0usize;
    for (idx, byte) in source.as_bytes().iter().enumerate() {
        if idx == target {
            break;
        }
        if *byte == b'\n' {
            line = line.saturating_add(1);
            line_start = idx + 1;
        }
    }
    let col_offset = target.saturating_sub(line_start);
    let col = u32::try_from(col_offset)
        .unwrap_or(u32::MAX)
        .saturating_add(1);
    (line, col)
}

/// Compute the deterministic domain-separated SHA-256 digest over deprecation state facts.
#[must_use]
pub fn deprecation_policy_digest(
    edition: &str,
    deprecated_body_spans: &[CachedDiagnosticSpan],
    has_deprecated_declarations: bool,
) -> Sha256Hex {
    let mut sorted = deprecated_body_spans.to_vec();
    sorted.sort();
    sorted.dedup();
    let mut hasher = handroll::Sha256::new();
    hasher.update(DEPRECATION_POLICY_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher, edition);
    hasher.update(&[u8::from(has_deprecated_declarations)]);
    hasher.update(&(sorted.len() as u64).to_be_bytes());
    for span in &sorted {
        hasher.update(&span.start.to_be_bytes());
        hasher.update(&span.end.to_be_bytes());
    }
    Sha256Hex::from_hasher(hasher)
}

fn validate_record_integrity(
    record: &DiagnosticReplayRecord,
    reasons: &mut Vec<DiagnosticReplayMissReason>,
) {
    if record.schema_version != DIAGNOSTIC_REPLAY_SCHEMA_VERSION {
        reasons.push(DiagnosticReplayMissReason::UnsupportedSchemaVersion {
            expected: DIAGNOSTIC_REPLAY_SCHEMA_VERSION,
            found: record.schema_version,
        });
        return;
    }
    let expected_digest = record.compute_digest();
    if record.record_digest != expected_digest {
        reasons.push(DiagnosticReplayMissReason::DigestMismatch {
            expected: expected_digest,
            found: record.record_digest.clone(),
        });
        return;
    }
    if let Err(error) = record.validate() {
        reasons.push(DiagnosticReplayMissReason::InvalidRecord {
            detail: error.to_string(),
        });
    }
}

fn check_provider_and_dependency_health(
    record: &DiagnosticReplayRecord,
    request: &DiagnosticReplayRequest<'_>,
    reasons: &mut Vec<DiagnosticReplayMissReason>,
) {
    if record.provider_failures.untracked_dependencies_observed
        || request
            .live_provider_failures
            .untracked_dependencies_observed
    {
        let detail = request
            .live_provider_failures
            .untracked_detail
            .clone()
            .or_else(|| record.provider_failures.untracked_detail.clone())
            .unwrap_or_else(|| "untracked dependency or file read observed".to_owned());
        reasons.push(DiagnosticReplayMissReason::UntrackedDependencies { detail });
    }
    if record.provider_failures.has_failures() || request.live_provider_failures.has_failures() {
        let mut failed: BTreeSet<String> = record
            .provider_failures
            .failed_provider_paths
            .iter()
            .cloned()
            .collect();
        failed.extend(
            request
                .live_provider_failures
                .failed_provider_paths
                .iter()
                .cloned(),
        );
        let mut suppressed: BTreeSet<String> = record
            .provider_failures
            .suppressed_dependent_paths
            .iter()
            .cloned()
            .collect();
        suppressed.extend(
            request
                .live_provider_failures
                .suppressed_dependent_paths
                .iter()
                .cloned(),
        );
        reasons.push(DiagnosticReplayMissReason::ProviderFailed {
            failed_providers: failed.into_iter().collect(),
            suppressed_dependents: suppressed.into_iter().collect(),
        });
    }
}

fn check_suppression_completeness(
    record: &DiagnosticReplayRecord,
    reasons: &mut Vec<DiagnosticReplayMissReason>,
) {
    if !record.suppressed_facts_complete {
        reasons.push(DiagnosticReplayMissReason::SuppressedFactsIncomplete {
            detail: format!(
                "producer record omitted suppressed diagnostics (suppressed_count={})",
                record.producer_suppressed_count
            ),
        });
    }
}

fn check_policy_compatibility(
    record: &DiagnosticReplayRecord,
    live_policy: &DiagnosticReplayPolicy,
    reasons: &mut Vec<DiagnosticReplayMissReason>,
) {
    if record.producer_policy.edition != live_policy.edition {
        reasons.push(DiagnosticReplayMissReason::EditionMismatch {
            cached: record.producer_policy.edition.clone(),
            live: live_policy.edition.clone(),
        });
    }
    if !record.producer_policy.lint_budgets_match(live_policy) {
        let mut diffs = Vec::new();
        if record.producer_policy.complexity_budget != live_policy.complexity_budget {
            diffs.push(format!(
                "complexity_budget: cached {:?}, live {:?}",
                record.producer_policy.complexity_budget, live_policy.complexity_budget
            ));
        }
        if record.producer_policy.kernel_complexity_budget != live_policy.kernel_complexity_budget {
            diffs.push(format!(
                "kernel_complexity_budget: cached {:?}, live {:?}",
                record.producer_policy.kernel_complexity_budget,
                live_policy.kernel_complexity_budget
            ));
        }
        if record.producer_policy.header_comment_budget != live_policy.header_comment_budget {
            diffs.push(format!(
                "header_comment_budget: cached {:?}, live {:?}",
                record.producer_policy.header_comment_budget, live_policy.header_comment_budget
            ));
        }
        reasons.push(DiagnosticReplayMissReason::LintBudgetMismatch {
            detail: diffs.join("; "),
        });
    }
}

fn check_module_states(
    record: &DiagnosticReplayRecord,
    request: &DiagnosticReplayRequest<'_>,
    reasons: &mut Vec<DiagnosticReplayMissReason>,
) {
    if record.modules.len() != request.live_sources.len()
        || !record
            .modules
            .keys()
            .all(|path| request.live_sources.contains_key(path))
    {
        let missing: Vec<String> = record
            .modules
            .keys()
            .filter(|path| !request.live_sources.contains_key(*path))
            .cloned()
            .collect();
        let extra: Vec<String> = request
            .live_sources
            .keys()
            .filter(|path| !record.modules.contains_key(*path))
            .cloned()
            .collect();
        reasons.push(DiagnosticReplayMissReason::ModuleSetMismatch {
            detail: format!(
                "missing: [{}], extra: [{}]",
                missing.join(", "),
                extra.join(", ")
            ),
        });
        return;
    }

    for (source_path, state) in &record.modules {
        if let Some(live_source) = request.live_sources.get(source_path) {
            let live_sha = Sha256Hex::of_bytes(live_source.as_bytes());
            if live_sha != state.source_sha256 {
                reasons.push(DiagnosticReplayMissReason::SourceCoordinatesShifted {
                    source_path: source_path.clone(),
                    expected_sha256: state.source_sha256.clone(),
                    found_sha256: live_sha,
                });
            }
        }
        if let Some(live_deprecations) = request.live_deprecation_states {
            match live_deprecations.get(source_path) {
                Some(live_dep) if live_dep == &state.deprecation => {}
                Some(live_dep) => {
                    reasons.push(DiagnosticReplayMissReason::DeprecationStateChanged {
                        source_path: source_path.clone(),
                        detail: format!(
                            "cached digest `{}`, live digest `{}`",
                            state.deprecation.policy_digest, live_dep.policy_digest
                        ),
                    });
                }
                None => {
                    reasons.push(DiagnosticReplayMissReason::DeprecationStateChanged {
                        source_path: source_path.clone(),
                        detail: "live deprecation state missing for module".to_owned(),
                    });
                }
            }
        }
        if let Some(live_scopes_map) = request.live_scoped_policies {
            match live_scopes_map.get(source_path) {
                Some(live_scopes) if live_scopes == &state.scoped_policies => {}
                Some(_) => {
                    reasons.push(DiagnosticReplayMissReason::ScopedPolicyChanged {
                        source_path: source_path.clone(),
                        detail: "scoped `@ faber allow/warn/deny(...)` directives differ"
                            .to_owned(),
                    });
                }
                None => {
                    reasons.push(DiagnosticReplayMissReason::ScopedPolicyChanged {
                        source_path: source_path.clone(),
                        detail: "live scoped policy list missing for module".to_owned(),
                    });
                }
            }
        }
    }
}

fn build_semantic_scopes_map(
    record: &DiagnosticReplayRecord,
) -> BTreeMap<&str, Vec<ScopedPolicyDirective>> {
    record
        .modules
        .iter()
        .map(|(path, state)| {
            let scopes = state
                .scoped_policies
                .iter()
                .map(RecordedScopedPolicy::to_semantic)
                .collect();
            (path.as_str(), scopes)
        })
        .collect()
}

fn resolve_static_arg_name(name: &str) -> Option<&'static str> {
    let idx = KNOWN_DIAGNOSTIC_ARG_NAMES.binary_search(&name).ok()?;
    KNOWN_DIAGNOSTIC_ARG_NAMES.get(idx).copied()
}

fn is_envelope_diagnostic(diagnostic: &Diagnostic) -> bool {
    let Some(id) = diagnostic.diagnostic_id() else {
        return true;
    };
    matches!(
        id,
        DiagnosticId::PackageBuildFailed
            | DiagnosticId::PackageFeatureNotYet
            | DiagnosticId::DeviceDescriptorInvalid
            | DiagnosticId::CodegenUnsupportedNotYet
            | DiagnosticId::CodegenSourceReemissionFailed
    )
}

const fn phase_tag_byte(phase: DiagnosticPhase) -> u8 {
    match phase {
        DiagnosticPhase::Io => 1,
        DiagnosticPhase::Lex => 2,
        DiagnosticPhase::Parse => 3,
        DiagnosticPhase::Resolve => 4,
        DiagnosticPhase::Lower => 5,
        DiagnosticPhase::Typecheck => 6,
        DiagnosticPhase::Analysis => 7,
        DiagnosticPhase::Mir => 8,
        DiagnosticPhase::Codegen => 9,
        DiagnosticPhase::Tool => 10,
    }
}

const fn cap_tag_byte(cap: DiagnosticCapPolicy) -> u8 {
    match cap {
        DiagnosticCapPolicy::None => 0,
        DiagnosticCapPolicy::Allow => 1,
        DiagnosticCapPolicy::Warn => 2,
    }
}

const fn level_tag_byte(level: DiagnosticLevelPolicy) -> u8 {
    match level {
        DiagnosticLevelPolicy::Allow => 1,
        DiagnosticLevelPolicy::Warn => 2,
        DiagnosticLevelPolicy::Deny => 3,
    }
}

fn hash_opt_str(hasher: &mut handroll::Sha256, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, text);
        }
        None => hasher.update(&[0]),
    }
}

fn hash_opt_u32(hasher: &mut handroll::Sha256, value: Option<u32>) {
    match value {
        Some(num) => {
            hasher.update(&[1]);
            hasher.update(&num.to_be_bytes());
        }
        None => hasher.update(&[0]),
    }
}

#[cfg(test)]
#[path = "diagnostic_replay_test.rs"]
mod diagnostic_replay_test;
