//! Track body inputs to imported templates, field walks, and default expressions separately from
//! ordinary declaration-only call signatures (G2, #346).
//!
//! Ordinary declaration-only callers depend only on a provider's exported signature surface. When
//! a consumer actually consumes an imported template (generic function or generic type body), a
//! `field_walk_template`, a struct/variant field default expression, or a function/method
//! parameter default expression, this module attaches a dedicated [`TemplateDepRecord`] bound to:
//!
//! 1. Provider [`LogicalModuleId`], export name, optional member name, and [`TemplateDepKind`].
//! 2. Ordered concrete instantiation arguments ([`ConcreteArgWitness`]: type, size, and policy).
//! 3. Effective policy digest when supplied.
//! 4. Normalized own body/default digest (with spans, `HirId`s, and arena-local IDs stripped) and
//!    every transitively reached private or public helper body digest.
//!
//! Unavailable bodies, missing `ResolvedGenericCall` witnesses, indirect/untracked template
//! references, or unresolved external helper callees always emit an explicit conservative miss
//! ([`TemplateMissReason`]) so downstream caches take the cold path. Unrelated ordinary callers
//! that import only non-template, non-defaulted declarations from the same provider keep an empty
//! `template_deps` list and remain reusable even when an unrelated template or default changes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use radix_module::driver::AnalyzedModule;
use radix_module::hir::visit::{
    HirVisitor, walk_block, walk_expr, walk_field, walk_function, walk_local, walk_method,
    walk_stmt,
};
use radix_module::hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirConst,
    HirConversionRoute, HirConversionTarget, HirEnum, HirEnumConversionRow, HirExpression,
    HirExpressionKind, HirField, HirFilum, HirFilumDirective, HirFilumMode, HirForMode,
    HirFunction, HirItemKind, HirLiteral, HirLocal, HirLoopGuardPolarity, HirNonNullKind,
    HirObjectField, HirObjectKey, HirOptionalChainKind, HirParam, HirPattern, HirPatternFamily,
    HirPolicyPattern, HirRangeKind, HirRangeStepFact, HirReductionOp, HirScanGroupDomain,
    HirScanKeyDomain, HirScanTotal, HirSortDirection, HirSortSource, HirStatement,
    HirStatementKind, HirStoreKind, HirStoreSite, HirStruct, HirTypeAlias, HirTypeParam,
    HirTypeParamConstraint, HirTypeParamDomain, HirUnOp,
};
use radix_module::lexer::{Interner, Symbol};
use radix_module::syntax::{GenericParamKind, JsonValue};
use radix_semantic::file_interface::{
    FileExportKind, InterfaceLibraryIdentity, snapshot_contract_ref_with_identity,
    snapshot_interface_type_with_identity,
};
use radix_semantic::{Resolver, TypeTable};
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
use radix_types::{
    AppliedArg, GenericPolicyArg, GenericWitness, IndexExpr, IndexId, SemanticGenericParamDefault,
    Type, TypeId, find_resolved_generic_call,
};
use serde::{Deserialize, Serialize};

use super::declaration_summary::canonical_interface_identity_for_module;
use super::{
    LogicalModuleId, PackageInstanceId, Sha256Hex, StoreContractError, hash_len_prefixed_str,
    normalize_source_path, validate_non_empty_field,
};
use crate::analyze::{AnalyzedProgram, ModuleId};

/// Schema version of the internal v1 template dependency payload.
pub const TEMPLATE_DEPS_SCHEMA_VERSION: u32 = 1;

const TEMPLATE_KEY_DOMAIN_V1: &[u8] = b"faber.ir-cache.template-deps.key.v1\0";
const TEMPLATE_BODY_DOMAIN_V1: &[u8] = b"faber.ir-cache.template-deps.body.v1\0";
const TEMPLATE_EFFECTIVE_DOMAIN_V1: &[u8] = b"faber.ir-cache.template-deps.effective.v1\0";
const TEMPLATE_MODULE_DOMAIN_V1: &[u8] = b"faber.ir-cache.template-deps.module.v1\0";
const TEMPLATE_PACKAGE_DOMAIN_V1: &[u8] = b"faber.ir-cache.template-deps.package.v1\0";

/// Typed errors produced while capturing, validating, or reloading template dependency records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateDepsError {
    /// Serialized record used an unsupported schema version.
    UnsupportedSchemaVersion {
        /// Version found in the record.
        found: u32,
        /// Expected version ([`TEMPLATE_DEPS_SCHEMA_VERSION`]).
        expected: u32,
    },
    /// A digest, identity, or path failed underlying store contract validation.
    Contract(StoreContractError),
    /// A module path could not be normalized into a [`LogicalModuleId`].
    InvalidModuleIdentity {
        /// Offending source path.
        path: String,
        /// Human-readable error detail.
        detail: String,
    },
    /// A structural or digest invariant on a dependency record failed.
    InvalidRecord {
        /// Human-readable explanation.
        detail: String,
    },
}

impl From<StoreContractError> for TemplateDepsError {
    fn from(error: StoreContractError) -> Self {
        Self::Contract(error)
    }
}

impl fmt::Display for TemplateDepsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported template dependency schema version {found} (expected {expected})"
            ),
            Self::Contract(error) => write!(f, "template dependency contract error: {error}"),
            Self::InvalidModuleIdentity { path, detail } => {
                write!(f, "invalid module identity `{path}`: {detail}")
            }
            Self::InvalidRecord { detail } => {
                write!(f, "invalid template dependency record: {detail}")
            }
        }
    }
}

impl std::error::Error for TemplateDepsError {}

/// Category of imported body input tracked independently of ordinary call signatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateDepKind {
    /// Instantiation of an imported generic function template body.
    GenericFunction,
    /// Instantiation of an imported generic struct, enum, or type-alias body.
    GenericType,
    /// Instantiation of an imported `field_walk_template` function body.
    FieldWalkTemplate,
    /// Consumption of an imported struct, union, or variant field default expression.
    StructFieldDefault,
    /// Consumption of an imported function or method parameter default expression.
    ParamDefault,
}

impl TemplateDepKind {
    /// Canonical lowercase label used in digest framing and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GenericFunction => "generic_function",
            Self::GenericType => "generic_type",
            Self::FieldWalkTemplate => "field_walk_template",
            Self::StructFieldDefault => "struct_field_default",
            Self::ParamDefault => "param_default",
        }
    }
}

/// Canonical, arena-independent witness for one concrete generic instantiation argument.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum ConcreteArgWitness {
    /// Normalized type snapshot JSON produced via `snapshot_interface_type_with_identity`.
    Type(String),
    /// Normalized compile-time size/index expression representation.
    Size(String),
    /// Normalized policy argument spelling.
    Policy(String),
}

impl ConcreteArgWitness {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::Type(value) => {
                hasher.update(&[0u8]);
                hash_len_prefixed_str(hasher, value);
            }
            Self::Size(value) => {
                hasher.update(&[1u8]);
                hash_len_prefixed_str(hasher, value);
            }
            Self::Policy(value) => {
                hasher.update(&[2u8]);
                hash_len_prefixed_str(hasher, value);
            }
        }
    }
}

/// Canonical key identifying one specific template/default consumption and instantiation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateInstantiationKey {
    /// Provider logical module defining the template or default.
    pub provider: LogicalModuleId,
    /// Exported declaration name on `provider`.
    pub export_name: String,
    /// Optional member name (field name for struct defaults, param name for param defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub member_name: Option<String>,
    /// Body-input dependency category.
    pub kind: TemplateDepKind,
    /// Ordered concrete instantiation arguments (empty for non-generic defaults).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub concrete_args: Vec<ConcreteArgWitness>,
    /// Effective policy fingerprint digest when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_digest: Option<Sha256Hex>,
    /// Domain-separated SHA-256 digest binding every field above.
    pub key_digest: Sha256Hex,
}

impl TemplateInstantiationKey {
    /// Construct a validated instantiation key with a freshly computed `key_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] if any identity or digest field fails validation.
    pub fn build(
        provider: LogicalModuleId,
        export_name: String,
        member_name: Option<String>,
        kind: TemplateDepKind,
        concrete_args: Vec<ConcreteArgWitness>,
        policy_digest: Option<Sha256Hex>,
    ) -> Result<Self, TemplateDepsError> {
        let mut key = Self {
            provider,
            export_name,
            member_name,
            kind,
            concrete_args,
            policy_digest,
            key_digest: Sha256Hex::of_bytes(b""),
        };
        key.key_digest = key.compute_digest();
        key.validate()?;
        Ok(key)
    }

    /// Recompute the domain-separated SHA-256 digest over all key fields.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(TEMPLATE_KEY_DOMAIN_V1);
        hash_len_prefixed_str(&mut hasher, &self.provider.canonical_label());
        hash_len_prefixed_str(&mut hasher, &self.export_name);
        match &self.member_name {
            Some(member) => {
                hasher.update(&[1u8]);
                hash_len_prefixed_str(&mut hasher, member);
            }
            None => hasher.update(&[0u8]),
        }
        hash_len_prefixed_str(&mut hasher, self.kind.as_str());
        hasher.update(&(self.concrete_args.len() as u64).to_be_bytes());
        for arg in &self.concrete_args {
            arg.hash_into(&mut hasher);
        }
        match &self.policy_digest {
            Some(digest) => {
                hasher.update(&[1u8]);
                hash_len_prefixed_str(&mut hasher, digest.as_str());
            }
            None => hasher.update(&[0u8]),
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate structural invariants and verify `key_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] if any field is empty, malformed, or tampered with.
    pub fn validate(&self) -> Result<(), TemplateDepsError> {
        self.provider.validate("template_key.provider")?;
        validate_non_empty_field("template_key.export_name", &self.export_name)?;
        if let Some(member) = &self.member_name {
            validate_non_empty_field("template_key.member_name", member)?;
        }
        if let Some(policy) = &self.policy_digest {
            policy.validate("template_key.policy_digest")?;
        }
        self.key_digest.validate("template_key.key_digest")?;
        let expected = self.compute_digest();
        if self.key_digest != expected {
            return Err(TemplateDepsError::InvalidRecord {
                detail: format!(
                    "template instantiation key digest mismatch for `{}::{}`",
                    self.provider.canonical_label(),
                    self.export_name
                ),
            });
        }
        Ok(())
    }
}

/// Typed fail-closed reason forcing an explicit conservative miss (cold path).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum TemplateMissReason {
    /// Imported template body was unavailable in both `FileInterface` and loaded provider HIR.
    TemplateBodyUnavailable {
        /// Provider module declaring the template.
        provider: LogicalModuleId,
        /// Exported template name.
        export_name: String,
    },
    /// Consumed field or parameter default expression body was unavailable.
    DefaultExprUnavailable {
        /// Provider module declaring the defaulted struct or callable.
        provider: LogicalModuleId,
        /// Exported struct or callable name.
        export_name: String,
        /// Field or parameter name lacking an available default expression.
        member_name: String,
    },
    /// Call or reference used an unsupported or untracked specialization path.
    UnsupportedSpecializationPath {
        /// Provider module defining the template.
        provider: LogicalModuleId,
        /// Exported template name.
        export_name: String,
        /// Specific reason specialization inputs could not be tracked.
        detail: String,
    },
    /// A template or default body transitively called a helper whose body could not be resolved.
    UnresolvedHelperCallee {
        /// Provider module owning the template or default.
        provider: LogicalModuleId,
        /// Root export name whose helper closure escaped tracked modules.
        export_name: String,
        /// Description of the unresolved callee.
        detail: String,
    },
    /// Consumer imported a provider binding that could not be resolved to a loaded module.
    UnresolvedProvider {
        /// Raw import binding spelling.
        binding: String,
    },
    /// Persisted dependency record failed structural or digest verification.
    InvalidRecord {
        /// Description of the verification failure.
        detail: String,
    },
}

impl fmt::Display for TemplateMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TemplateBodyUnavailable {
                provider,
                export_name,
            } => write!(
                f,
                "template body unavailable for `{}::{export_name}`",
                provider.canonical_label()
            ),
            Self::DefaultExprUnavailable {
                provider,
                export_name,
                member_name,
            } => write!(
                f,
                "default expression unavailable for `{}::{export_name}.{member_name}`",
                provider.canonical_label()
            ),
            Self::UnsupportedSpecializationPath {
                provider,
                export_name,
                detail,
            } => write!(
                f,
                "unsupported specialization path for `{}::{export_name}`: {detail}",
                provider.canonical_label()
            ),
            Self::UnresolvedHelperCallee {
                provider,
                export_name,
                detail,
            } => write!(
                f,
                "unresolved helper callee inside `{}::{export_name}`: {detail}",
                provider.canonical_label()
            ),
            Self::UnresolvedProvider { binding } => {
                write!(f, "unresolved imported provider binding `{binding}`")
            }
            Self::InvalidRecord { detail } => {
                write!(f, "invalid template dependency record: {detail}")
            }
        }
    }
}

/// Complete tracked dependency record for one consumed template, field walk, or default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateDepRecord {
    /// Canonical instantiation key binding provider, export, kind, concrete args, and policy.
    pub key: TemplateInstantiationKey,
    /// Normalized digest of the template body, generic type definition, or default expression.
    pub own_body_digest: Sha256Hex,
    /// Canonical map of every transitively reached private or public helper name to its normalized
    /// own body digest.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub helper_digests: BTreeMap<String, Sha256Hex>,
    /// Domain-separated SHA-256 digest combining `own_body_digest`, `helper_digests`, and
    /// `key.policy_digest`.
    pub effective_body_digest: Sha256Hex,
}

impl TemplateDepRecord {
    /// Build a validated record with a freshly computed `effective_body_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] if validation fails.
    pub fn build(
        key: TemplateInstantiationKey,
        own_body_digest: Sha256Hex,
        helper_digests: BTreeMap<String, Sha256Hex>,
    ) -> Result<Self, TemplateDepsError> {
        let effective_body_digest = compute_effective_body_digest(
            &own_body_digest,
            &helper_digests,
            key.policy_digest.as_ref(),
        );
        let record = Self {
            key,
            own_body_digest,
            helper_digests,
            effective_body_digest,
        };
        record.validate()?;
        Ok(record)
    }

    /// Validate nested key, digest formats, and recomputed `effective_body_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] on any mismatch or malformed digest.
    pub fn validate(&self) -> Result<(), TemplateDepsError> {
        self.key.validate()?;
        self.own_body_digest
            .validate("template_dep.own_body_digest")?;
        for (helper_name, digest) in &self.helper_digests {
            validate_non_empty_field("template_dep.helper_digests.name", helper_name)?;
            digest.validate("template_dep.helper_digests.digest")?;
        }
        self.effective_body_digest
            .validate("template_dep.effective_body_digest")?;
        let expected = compute_effective_body_digest(
            &self.own_body_digest,
            &self.helper_digests,
            self.key.policy_digest.as_ref(),
        );
        if self.effective_body_digest != expected {
            return Err(TemplateDepsError::InvalidRecord {
                detail: format!(
                    "effective body digest mismatch for `{}::{}`",
                    self.key.provider.canonical_label(),
                    self.key.export_name
                ),
            });
        }
        Ok(())
    }
}

fn compute_effective_body_digest(
    own_body_digest: &Sha256Hex,
    helper_digests: &BTreeMap<String, Sha256Hex>,
    policy_digest: Option<&Sha256Hex>,
) -> Sha256Hex {
    let mut hasher = handroll::Sha256::new();
    hasher.update(TEMPLATE_EFFECTIVE_DOMAIN_V1);
    hash_len_prefixed_str(&mut hasher, own_body_digest.as_str());
    hasher.update(&(helper_digests.len() as u64).to_be_bytes());
    for (name, digest) in helper_digests {
        hash_len_prefixed_str(&mut hasher, name);
        hash_len_prefixed_str(&mut hasher, digest.as_str());
    }
    match policy_digest {
        Some(policy) => {
            hasher.update(&[1u8]);
            hash_len_prefixed_str(&mut hasher, policy.as_str());
        }
        None => hasher.update(&[0u8]),
    }
    Sha256Hex::from_hasher(hasher)
}

/// Normalized body digests captured for one provider module's functions, templates, and defaults.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderTemplateBodies {
    /// Owning provider logical module.
    pub module: LogicalModuleId,
    /// Own normalized body digest of every function (both public and private) keyed by `"fn:<name>"`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub functions: BTreeMap<String, Sha256Hex>,
    /// Own normalized body digest of every `field_walk_template` (`None` if body unavailable).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub field_walk_templates: BTreeMap<String, Option<Sha256Hex>>,
    /// Normalized structural/method/default body digest for each generic struct, enum, or alias.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub generic_types: BTreeMap<String, Sha256Hex>,
    /// Struct name -> field name -> normalized default expression digest (`None` if unavailable).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub struct_field_defaults: BTreeMap<String, BTreeMap<String, Option<Sha256Hex>>>,
    /// Function/method name -> param name -> normalized default expression digest (`None` if unavailable).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub param_defaults: BTreeMap<String, BTreeMap<String, Option<Sha256Hex>>>,
    /// Normalized initializer digest for each top-level constant keyed by `"const:<name>"`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub constants: BTreeMap<String, Sha256Hex>,
}

/// Per-consumer-module template and default dependency record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleTemplateDeps {
    /// Envelope schema version ([`TEMPLATE_DEPS_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Consuming logical module.
    pub consumer: LogicalModuleId,
    /// Providers imported strictly through ordinary non-template, non-defaulted declarations.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub ordinary_deps: BTreeSet<LogicalModuleId>,
    /// Tracked template, field-walk, and default body dependency records sorted by `key_digest`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub template_deps: Vec<TemplateDepRecord>,
    /// Explicit conservative miss reasons forcing a cold path for this consumer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub miss_reasons: Vec<TemplateMissReason>,
    /// Domain-separated SHA-256 digest binding every field above.
    pub record_digest: Sha256Hex,
}

impl ModuleTemplateDeps {
    /// Construct a canonically sorted, deduplicated, digest-signed [`ModuleTemplateDeps`].
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] if any nested identity or digest fails validation.
    pub fn build(
        consumer: LogicalModuleId,
        ordinary_deps: BTreeSet<LogicalModuleId>,
        mut template_deps: Vec<TemplateDepRecord>,
        mut miss_reasons: Vec<TemplateMissReason>,
    ) -> Result<Self, TemplateDepsError> {
        template_deps.sort_by(|left, right| left.key.cmp(&right.key));
        template_deps.dedup_by(|left, right| left.key.key_digest == right.key.key_digest);
        miss_reasons.sort();
        miss_reasons.dedup();
        let mut record = Self {
            schema_version: TEMPLATE_DEPS_SCHEMA_VERSION,
            consumer,
            ordinary_deps,
            template_deps,
            miss_reasons,
            record_digest: Sha256Hex::of_bytes(b""),
        };
        record.record_digest = record.compute_digest();
        record.validate()?;
        Ok(record)
    }

    /// Recompute the domain-separated SHA-256 digest over all fields.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(TEMPLATE_MODULE_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        hash_len_prefixed_str(&mut hasher, &self.consumer.canonical_label());
        hasher.update(&(self.ordinary_deps.len() as u64).to_be_bytes());
        for dep in &self.ordinary_deps {
            hash_len_prefixed_str(&mut hasher, &dep.canonical_label());
        }
        hasher.update(&(self.template_deps.len() as u64).to_be_bytes());
        for dep in &self.template_deps {
            hash_len_prefixed_str(&mut hasher, dep.key.key_digest.as_str());
            hash_len_prefixed_str(&mut hasher, dep.own_body_digest.as_str());
            hash_len_prefixed_str(&mut hasher, dep.effective_body_digest.as_str());
        }
        hasher.update(&(self.miss_reasons.len() as u64).to_be_bytes());
        for reason in &self.miss_reasons {
            hash_len_prefixed_str(&mut hasher, &reason.to_string());
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate schema version, nested records, and `record_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] on any schema, invariant, or digest mismatch.
    pub fn validate(&self) -> Result<(), TemplateDepsError> {
        if self.schema_version != TEMPLATE_DEPS_SCHEMA_VERSION {
            return Err(TemplateDepsError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: TEMPLATE_DEPS_SCHEMA_VERSION,
            });
        }
        self.consumer.validate("module_template_deps.consumer")?;
        for dep in &self.ordinary_deps {
            dep.validate("module_template_deps.ordinary_deps")?;
        }
        for rec in &self.template_deps {
            rec.validate()?;
        }
        self.record_digest.validate("module_template_deps.digest")?;
        let expected = self.compute_digest();
        if self.record_digest != expected {
            return Err(TemplateDepsError::InvalidRecord {
                detail: format!(
                    "module template deps digest mismatch for `{}`",
                    self.consumer.canonical_label()
                ),
            });
        }
        Ok(())
    }

    /// Returns `true` when at least one explicit conservative miss was recorded.
    #[must_use]
    pub const fn has_conservative_miss(&self) -> bool {
        !self.miss_reasons.is_empty()
    }

    /// Returns `true` when this consumer has zero tracked template/default dependencies and zero
    /// conservative misses (purely ordinary declaration-only usage).
    #[must_use]
    pub const fn is_ordinary_only(&self) -> bool {
        self.template_deps.is_empty() && self.miss_reasons.is_empty()
    }

    /// Returns `true` when any tracked dependency references `(provider, export_name)`.
    #[must_use]
    pub fn depends_on_template(&self, provider: &LogicalModuleId, export_name: &str) -> bool {
        self.template_deps
            .iter()
            .any(|dep| &dep.key.provider == provider && dep.key.export_name == export_name)
    }

    /// Returns `true` when any tracked dependency consumes `struct_name.field_name`'s default.
    #[must_use]
    pub fn depends_on_field_default(
        &self,
        provider: &LogicalModuleId,
        struct_name: &str,
        field_name: &str,
    ) -> bool {
        self.template_deps.iter().any(|dep| {
            dep.key.kind == TemplateDepKind::StructFieldDefault
                && &dep.key.provider == provider
                && dep.key.export_name == struct_name
                && dep.key.member_name.as_deref() == Some(field_name)
        })
    }

    /// Returns `true` when any tracked dependency consumes `func_name`'s `param_name` default.
    #[must_use]
    pub fn depends_on_param_default(
        &self,
        provider: &LogicalModuleId,
        func_name: &str,
        param_name: &str,
    ) -> bool {
        self.template_deps.iter().any(|dep| {
            dep.key.kind == TemplateDepKind::ParamDefault
                && &dep.key.provider == provider
                && dep.key.export_name == func_name
                && dep.key.member_name.as_deref() == Some(param_name)
        })
    }

    /// Returns `true` when any tracked dependency transitively includes `helper_key`
    /// (for example `"fn:scale_impl"` or `"provider.fab::fn:scale_impl"`).
    #[must_use]
    pub fn depends_on_helper(&self, helper_key: &str) -> bool {
        self.template_deps
            .iter()
            .any(|dep| dep.helper_digests.contains_key(helper_key))
    }
}

/// Package-wide template, field-walk, helper, and default dependency snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageTemplateDeps {
    /// Envelope schema version ([`TEMPLATE_DEPS_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Effective policy fingerprint digest used during capture, if supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_digest: Option<Sha256Hex>,
    /// Per-consumer-module dependency records keyed by canonical [`LogicalModuleId`].
    pub modules: BTreeMap<LogicalModuleId, ModuleTemplateDeps>,
    /// Normalized body digests for every provider module in the package.
    pub provider_bodies: BTreeMap<LogicalModuleId, ProviderTemplateBodies>,
    /// Domain-separated SHA-256 digest binding the whole snapshot.
    pub package_digest: Sha256Hex,
}

impl PackageTemplateDeps {
    /// Build a validated, digest-signed [`PackageTemplateDeps`].
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] if any nested module record or digest fails validation.
    pub fn build(
        policy_digest: Option<Sha256Hex>,
        modules: BTreeMap<LogicalModuleId, ModuleTemplateDeps>,
        provider_bodies: BTreeMap<LogicalModuleId, ProviderTemplateBodies>,
    ) -> Result<Self, TemplateDepsError> {
        let mut pkg = Self {
            schema_version: TEMPLATE_DEPS_SCHEMA_VERSION,
            policy_digest,
            modules,
            provider_bodies,
            package_digest: Sha256Hex::of_bytes(b""),
        };
        pkg.package_digest = pkg.compute_digest();
        pkg.validate()?;
        Ok(pkg)
    }

    /// Recompute the domain-separated SHA-256 digest over all modules and policy.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(TEMPLATE_PACKAGE_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        match &self.policy_digest {
            Some(digest) => {
                hasher.update(&[1u8]);
                hash_len_prefixed_str(&mut hasher, digest.as_str());
            }
            None => hasher.update(&[0u8]),
        }
        hasher.update(&(self.modules.len() as u64).to_be_bytes());
        for (module, deps) in &self.modules {
            hash_len_prefixed_str(&mut hasher, &module.canonical_label());
            hash_len_prefixed_str(&mut hasher, deps.record_digest.as_str());
        }
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate schema version, policy digest, nested module records, and `package_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] on any mismatch or malformed record.
    pub fn validate(&self) -> Result<(), TemplateDepsError> {
        if self.schema_version != TEMPLATE_DEPS_SCHEMA_VERSION {
            return Err(TemplateDepsError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: TEMPLATE_DEPS_SCHEMA_VERSION,
            });
        }
        if let Some(policy) = &self.policy_digest {
            policy.validate("package_template_deps.policy_digest")?;
        }
        for deps in self.modules.values() {
            deps.validate()?;
        }
        self.package_digest
            .validate("package_template_deps.digest")?;
        let expected = self.compute_digest();
        if self.package_digest != expected {
            return Err(TemplateDepsError::InvalidRecord {
                detail: "package template deps digest mismatch".to_owned(),
            });
        }
        Ok(())
    }

    /// Serialize this snapshot to deterministic canonical JSON after validating invariants.
    ///
    /// Uses a wire envelope with sorted entry lists because `serde_json` requires string map keys
    /// while [`PackageTemplateDeps`] keys its maps by structured [`LogicalModuleId`].
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] if validation or JSON serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, TemplateDepsError> {
        self.validate()?;
        let wire = PersistedPackageTemplateDepsWire {
            schema_version: self.schema_version,
            policy_digest: self.policy_digest.clone(),
            modules: self.modules.values().cloned().collect(),
            provider_bodies: self.provider_bodies.values().cloned().collect(),
            package_digest: self.package_digest.clone(),
        };
        serde_json::to_string(&wire).map_err(|error| TemplateDepsError::InvalidRecord {
            detail: format!("failed to serialize package template deps: {error}"),
        })
    }

    /// Deserialize and strictly validate a canonical JSON [`PackageTemplateDeps`].
    ///
    /// Checks `schema_version` before full struct decoding so unsupported versions always report
    /// [`TemplateDepsError::UnsupportedSchemaVersion`].
    ///
    /// # Errors
    ///
    /// Returns [`TemplateDepsError`] on malformed JSON, unknown fields, duplicate keys, unsupported
    /// schema version, or failed digest/invariant verification.
    pub fn from_canonical_json(input: &str) -> Result<Self, TemplateDepsError> {
        let value: serde_json::Value =
            serde_json::from_str(input).map_err(|error| TemplateDepsError::InvalidRecord {
                detail: format!("invalid package template deps JSON: {error}"),
            })?;
        let object = value
            .as_object()
            .ok_or_else(|| TemplateDepsError::InvalidRecord {
                detail: "package template deps root must be a JSON object".to_owned(),
            })?;
        let raw_version =
            object
                .get("schema_version")
                .ok_or_else(|| TemplateDepsError::InvalidRecord {
                    detail: "package template deps missing `schema_version`".to_owned(),
                })?;
        let version_u64 = raw_version
            .as_u64()
            .ok_or_else(|| TemplateDepsError::InvalidRecord {
                detail: format!("invalid `schema_version`: {raw_version}"),
            })?;
        let found = u32::try_from(version_u64).map_err(|_| TemplateDepsError::InvalidRecord {
            detail: format!("`schema_version` {version_u64} exceeds u32::MAX"),
        })?;
        if found != TEMPLATE_DEPS_SCHEMA_VERSION {
            return Err(TemplateDepsError::UnsupportedSchemaVersion {
                found,
                expected: TEMPLATE_DEPS_SCHEMA_VERSION,
            });
        }
        let wire: PersistedPackageTemplateDepsWire =
            serde_json::from_value(value).map_err(|error| TemplateDepsError::InvalidRecord {
                detail: format!("failed to decode package template deps: {error}"),
            })?;
        let mut modules = BTreeMap::new();
        for entry in wire.modules {
            let key = entry.consumer.clone();
            if modules.insert(key.clone(), entry).is_some() {
                return Err(TemplateDepsError::InvalidRecord {
                    detail: format!(
                        "duplicate module entry `{}` in persisted template deps",
                        key.canonical_label()
                    ),
                });
            }
        }
        let mut provider_bodies = BTreeMap::new();
        for entry in wire.provider_bodies {
            let key = entry.module.clone();
            if provider_bodies.insert(key.clone(), entry).is_some() {
                return Err(TemplateDepsError::InvalidRecord {
                    detail: format!(
                        "duplicate provider body entry `{}` in persisted template deps",
                        key.canonical_label()
                    ),
                });
            }
        }
        let pkg = Self {
            schema_version: wire.schema_version,
            policy_digest: wire.policy_digest,
            modules,
            provider_bodies,
            package_digest: wire.package_digest,
        };
        pkg.validate()?;
        Ok(pkg)
    }

    /// Returns `true` when any module in the snapshot recorded a conservative miss reason.
    #[must_use]
    pub fn has_conservative_miss(&self) -> bool {
        self.modules
            .values()
            .any(ModuleTemplateDeps::has_conservative_miss)
    }

    /// Return the first recorded conservative miss reason across all modules, if any.
    #[must_use]
    pub fn first_miss_reason(&self) -> Option<&TemplateMissReason> {
        self.modules
            .values()
            .find_map(|deps| deps.miss_reasons.first())
    }
}

/// JSON-compatible canonical wire representation of [`PackageTemplateDeps`].
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PersistedPackageTemplateDepsWire {
    schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    policy_digest: Option<Sha256Hex>,
    modules: Vec<ModuleTemplateDeps>,
    provider_bodies: Vec<ProviderTemplateBodies>,
    package_digest: Sha256Hex,
}

/// Typed reason explaining why a consumer's template/default reuse was invalidated.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TemplateInvalidationReason {
    /// Consumer had no baseline [`ModuleTemplateDeps`] snapshot.
    NoBaselineModule,
    /// A consumed generic template, generic type, or field-walk template body changed.
    TemplateBodyChanged {
        /// Instantiation key digest of the changed template.
        key_digest: Sha256Hex,
        /// Provider module owning the template.
        provider: LogicalModuleId,
        /// Exported template name.
        export_name: String,
        /// Template dependency kind.
        dep_kind: TemplateDepKind,
    },
    /// One or more private/public helpers transitively called by a template/default changed.
    HelperBodyChanged {
        /// Instantiation key digest of the affected template/default.
        key_digest: Sha256Hex,
        /// Provider module owning the root template/default.
        provider: LogicalModuleId,
        /// Exported root template/default name.
        export_name: String,
        /// Sorted canonical names of helpers added, removed, or modified.
        changed_helpers: Vec<String>,
    },
    /// A consumed struct field default or parameter default expression changed.
    DefaultExprChanged {
        /// Instantiation key digest of the affected default.
        key_digest: Sha256Hex,
        /// Provider module declaring the defaulted struct or callable.
        provider: LogicalModuleId,
        /// Exported struct or callable name.
        export_name: String,
        /// Field or parameter name whose default expression changed.
        member_name: Option<String>,
    },
    /// The set of consumed instantiation keys (including concrete type/size/policy args) changed.
    InstantiationSetChanged {
        /// New key digests present only in `current`.
        added: Vec<Sha256Hex>,
        /// Baseline key digests absent from `current`.
        removed: Vec<Sha256Hex>,
    },
    /// Relevant effective policy digest changed for a consumed template/default.
    PolicyChanged {
        /// Instantiation key digest whose policy differed.
        key_digest: Sha256Hex,
    },
}

/// Fail-closed verdict for reusing a consumer's template/default-dependent outputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
pub enum TemplateReuseVerdict {
    /// Every consumed template, field walk, helper closure, default, and policy matches baseline.
    Reusable,
    /// At least one consumed template, helper, default, instantiation arg, or policy changed.
    Invalidated {
        /// Sorted, deduplicated invalidation reasons.
        reasons: Vec<TemplateInvalidationReason>,
    },
    /// Unavailable body, unsupported specialization path, or invalid record forces the cold path.
    ConservativeMiss {
        /// Sorted, deduplicated conservative miss reasons.
        reasons: Vec<TemplateMissReason>,
    },
}

impl TemplateReuseVerdict {
    /// Returns `true` only when template/default dependencies are verified reusable.
    #[must_use]
    pub const fn is_reusable(&self) -> bool {
        matches!(self, Self::Reusable)
    }

    /// Returns `true` when invalidated by a tracked template, helper, default, or key change.
    #[must_use]
    pub const fn is_invalidated(&self) -> bool {
        matches!(self, Self::Invalidated { .. })
    }

    /// Returns `true` when forced onto the cold path due to unavailable/unsupported inputs.
    #[must_use]
    pub const fn is_conservative_miss(&self) -> bool {
        matches!(self, Self::ConservativeMiss { .. })
    }
}

/// Evaluate template/default reuse for one consumer module against an optional baseline.
///
/// Ordinary declaration-only callers (empty `template_deps`, zero `miss_reasons`) stay
/// [`TemplateReuseVerdict::Reusable`] even when unrelated templates or defaults in the same
/// provider are modified. Unavailable bodies, unsupported specialization paths, or tampered
/// records always return [`TemplateReuseVerdict::ConservativeMiss`].
#[must_use]
pub fn evaluate_module_template_reuse(
    baseline: Option<&ModuleTemplateDeps>,
    current: &ModuleTemplateDeps,
) -> TemplateReuseVerdict {
    if let Err(err) = current.validate() {
        return TemplateReuseVerdict::ConservativeMiss {
            reasons: vec![TemplateMissReason::InvalidRecord {
                detail: err.to_string(),
            }],
        };
    }
    if current.has_conservative_miss() {
        return TemplateReuseVerdict::ConservativeMiss {
            reasons: current.miss_reasons.clone(),
        };
    }
    let Some(base) = baseline else {
        return TemplateReuseVerdict::Invalidated {
            reasons: vec![TemplateInvalidationReason::NoBaselineModule],
        };
    };
    if let Err(err) = base.validate() {
        return TemplateReuseVerdict::ConservativeMiss {
            reasons: vec![TemplateMissReason::InvalidRecord {
                detail: err.to_string(),
            }],
        };
    }
    if base.has_conservative_miss() {
        return TemplateReuseVerdict::ConservativeMiss {
            reasons: base.miss_reasons.clone(),
        };
    }

    let base_map: BTreeMap<&Sha256Hex, &TemplateDepRecord> = base
        .template_deps
        .iter()
        .map(|rec| (&rec.key.key_digest, rec))
        .collect();
    let cur_map: BTreeMap<&Sha256Hex, &TemplateDepRecord> = current
        .template_deps
        .iter()
        .map(|rec| (&rec.key.key_digest, rec))
        .collect();

    let mut reasons = Vec::new();
    let mut added = Vec::new();
    let mut removed = Vec::new();
    for key in cur_map.keys() {
        if !base_map.contains_key(key) {
            added.push((*key).clone());
        }
    }
    for key in base_map.keys() {
        if !cur_map.contains_key(key) {
            removed.push((*key).clone());
        }
    }
    if !added.is_empty() || !removed.is_empty() {
        added.sort();
        removed.sort();
        reasons.push(TemplateInvalidationReason::InstantiationSetChanged { added, removed });
    }

    for (key_digest, cur_rec) in &cur_map {
        let Some(base_rec) = base_map.get(key_digest) else {
            continue;
        };
        if cur_rec.key.policy_digest != base_rec.key.policy_digest {
            reasons.push(TemplateInvalidationReason::PolicyChanged {
                key_digest: (*key_digest).clone(),
            });
        }
        if cur_rec.own_body_digest != base_rec.own_body_digest {
            match cur_rec.key.kind {
                TemplateDepKind::StructFieldDefault | TemplateDepKind::ParamDefault => {
                    reasons.push(TemplateInvalidationReason::DefaultExprChanged {
                        key_digest: (*key_digest).clone(),
                        provider: cur_rec.key.provider.clone(),
                        export_name: cur_rec.key.export_name.clone(),
                        member_name: cur_rec.key.member_name.clone(),
                    });
                }
                TemplateDepKind::GenericFunction
                | TemplateDepKind::GenericType
                | TemplateDepKind::FieldWalkTemplate => {
                    reasons.push(TemplateInvalidationReason::TemplateBodyChanged {
                        key_digest: (*key_digest).clone(),
                        provider: cur_rec.key.provider.clone(),
                        export_name: cur_rec.key.export_name.clone(),
                        dep_kind: cur_rec.key.kind,
                    });
                }
            }
        }
        if cur_rec.helper_digests != base_rec.helper_digests {
            let mut changed_helpers = Vec::new();
            for (name, cur_digest) in &cur_rec.helper_digests {
                if base_rec.helper_digests.get(name) != Some(cur_digest) {
                    changed_helpers.push(name.clone());
                }
            }
            for name in base_rec.helper_digests.keys() {
                if !cur_rec.helper_digests.contains_key(name) {
                    changed_helpers.push(name.clone());
                }
            }
            changed_helpers.sort();
            changed_helpers.dedup();
            reasons.push(TemplateInvalidationReason::HelperBodyChanged {
                key_digest: (*key_digest).clone(),
                provider: cur_rec.key.provider.clone(),
                export_name: cur_rec.key.export_name.clone(),
                changed_helpers,
            });
        }
        if reasons.is_empty() && cur_rec.effective_body_digest != base_rec.effective_body_digest {
            reasons.push(TemplateInvalidationReason::TemplateBodyChanged {
                key_digest: (*key_digest).clone(),
                provider: cur_rec.key.provider.clone(),
                export_name: cur_rec.key.export_name.clone(),
                dep_kind: cur_rec.key.kind,
            });
        }
    }

    reasons.sort();
    reasons.dedup();
    if reasons.is_empty() {
        TemplateReuseVerdict::Reusable
    } else {
        TemplateReuseVerdict::Invalidated { reasons }
    }
}

/// Evaluate template/default reuse for every module in `current` against an optional package
/// baseline.
#[must_use]
pub fn evaluate_package_template_reuse(
    baseline: Option<&PackageTemplateDeps>,
    current: &PackageTemplateDeps,
) -> BTreeMap<LogicalModuleId, TemplateReuseVerdict> {
    let mut verdicts = BTreeMap::new();
    for (module, cur_deps) in &current.modules {
        let base_deps = baseline.and_then(|base| base.modules.get(module));
        verdicts.insert(
            module.clone(),
            evaluate_module_template_reuse(base_deps, cur_deps),
        );
    }
    verdicts
}

// ---------------------------------------------------------------------------
// Extraction from real `AnalyzedProgram` builds
// ---------------------------------------------------------------------------

/// Indexed top-level definitions and normalized bodies for one analyzed module.
struct IndexedModule<'a> {
    logical: LogicalModuleId,
    identity: InterfaceLibraryIdentity,
    analysis: &'a AnalyzedModule,
    local_def_names: BTreeMap<u32, String>,
    functions_by_name: BTreeMap<String, &'a HirFunction>,
    functions_by_def: BTreeMap<u32, (String, &'a HirFunction)>,
    methods_by_def: BTreeMap<u32, (String, String, &'a HirFunction)>,
    structs_by_name: BTreeMap<String, &'a HirStruct>,
    enums_by_name: BTreeMap<String, &'a HirEnum>,
    aliases_by_name: BTreeMap<String, &'a HirTypeAlias>,
    constants_by_def: BTreeMap<u32, (String, &'a HirConst)>,
    import_bindings: BTreeMap<u32, ImportTarget>,
    bodies: ProviderTemplateBodies,
}

#[derive(Clone)]
enum ImportTarget {
    Namespace {
        target: ModuleId,
    },
    Selective {
        target: ModuleId,
        export_name: String,
    },
    /// Verified external library import (already fingerprinted via `selected_libraries` /
    /// `norma_identity` in `PackageInputFingerprint`).
    ExternalLibrary,
    Unresolved {
        binding: String,
    },
}

/// Capture normalized provider body digests and per-consumer template/field-walk/default dependency
/// records directly from a real [`AnalyzedProgram`] produced by `analyze_package`.
///
/// # Errors
///
/// Returns [`TemplateDepsError`] if a package-relative path cannot be normalized or a constructed
/// record fails self-validation.
pub fn capture_template_deps_from_analyzed_program(
    package: PackageInstanceId,
    program: &AnalyzedProgram,
    policy_digest: Option<Sha256Hex>,
) -> Result<PackageTemplateDeps, TemplateDepsError> {
    let mut mod_to_logical: BTreeMap<ModuleId, LogicalModuleId> = BTreeMap::new();
    for (mod_id, node) in &program.nodes {
        let rel = rel_path_string(&program.spec.package_root, &node.path)?;
        let logical = LogicalModuleId::new(package.clone(), rel).map_err(|err| {
            TemplateDepsError::InvalidModuleIdentity {
                path: node.path.display().to_string(),
                detail: err.to_string(),
            }
        })?;
        mod_to_logical.insert(mod_id.clone(), logical);
    }

    let mut indexed: BTreeMap<ModuleId, IndexedModule<'_>> = BTreeMap::new();
    for (mod_id, node) in &program.nodes {
        let Some(logical) = mod_to_logical.get(mod_id).cloned() else {
            continue;
        };
        let local_edges = program.imports.local_edges(mod_id);
        let entry = index_module(
            logical,
            &node.analysis,
            local_edges,
            &node.expanded_library_imports,
        );
        indexed.insert(mod_id.clone(), entry);
    }

    let mut modules: BTreeMap<LogicalModuleId, ModuleTemplateDeps> = BTreeMap::new();
    let mut provider_bodies: BTreeMap<LogicalModuleId, ProviderTemplateBodies> = BTreeMap::new();

    for (mod_id, idx) in &indexed {
        provider_bodies.insert(idx.logical.clone(), idx.bodies.clone());
        if !program.nodes.contains_key(mod_id) {
            continue;
        }
        let deps = capture_consumer_deps(mod_id, idx, program, &indexed, policy_digest.as_ref())?;
        modules.insert(idx.logical.clone(), deps);
    }

    PackageTemplateDeps::build(policy_digest, modules, provider_bodies)
}

fn rel_path_string(
    root: &std::path::Path,
    path: &std::path::Path,
) -> Result<String, TemplateDepsError> {
    let rel = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    normalize_source_path(&rel).map_err(|err| TemplateDepsError::InvalidModuleIdentity {
        path: path.display().to_string(),
        detail: err.to_string(),
    })
}

fn index_module<'a>(
    logical: LogicalModuleId,
    analysis: &'a AnalyzedModule,
    local_edges: &[(String, ModuleId)],
    expanded_library_imports: &[crate::LibraryImportBinding],
) -> IndexedModule<'a> {
    let identity = canonical_interface_identity_for_module(&logical);
    let interner = &analysis.interner;

    let mut local_def_names: BTreeMap<u32, String> = BTreeMap::new();
    let mut functions_by_name: BTreeMap<String, &'a HirFunction> = BTreeMap::new();
    let mut functions_by_def: BTreeMap<u32, (String, &'a HirFunction)> = BTreeMap::new();
    let mut methods_by_def: BTreeMap<u32, (String, String, &'a HirFunction)> = BTreeMap::new();
    let mut structs_by_name: BTreeMap<String, &'a HirStruct> = BTreeMap::new();
    let mut enums_by_name: BTreeMap<String, &'a HirEnum> = BTreeMap::new();
    let mut aliases_by_name: BTreeMap<String, &'a HirTypeAlias> = BTreeMap::new();
    let mut constants_by_name: BTreeMap<String, &'a HirConst> = BTreeMap::new();
    let mut constants_by_def: BTreeMap<u32, (String, &'a HirConst)> = BTreeMap::new();
    let mut import_bindings: BTreeMap<u32, ImportTarget> = BTreeMap::new();

    for item in &analysis.hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                let name = interner.resolve(func.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("fn:{name}"));
                functions_by_name.insert(name.clone(), func);
                functions_by_def.insert(item.def_id.0, (name, func));
            }
            HirItemKind::Struct(strukt) => {
                let sname = interner.resolve(strukt.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("struct:{sname}"));
                for method in &strukt.methods {
                    let mname = interner.resolve(method.func.name).to_owned();
                    local_def_names.insert(method.def_id.0, format!("method:{sname}.{mname}"));
                    methods_by_def.insert(method.def_id.0, (sname.clone(), mname, &method.func));
                }
                structs_by_name.insert(sname, strukt);
            }
            HirItemKind::Enum(enm) => {
                let ename = interner.resolve(enm.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("enum:{ename}"));
                for variant in &enm.variants {
                    let vname = interner.resolve(variant.name);
                    local_def_names.insert(variant.def_id.0, format!("variant:{ename}.{vname}"));
                }
                enums_by_name.insert(ename, enm);
            }
            HirItemKind::Interface(iface) => {
                let iname = interner.resolve(iface.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("iface:{iname}"));
            }
            HirItemKind::TypeAlias(alias) => {
                let aname = interner.resolve(alias.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("alias:{aname}"));
                aliases_by_name.insert(aname, alias);
            }
            HirItemKind::Constant(constant) => {
                let cname = interner.resolve(constant.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("const:{cname}"));
                constants_by_name.insert(cname.clone(), constant);
                constants_by_def.insert(item.def_id.0, (cname, constant));
            }
            HirItemKind::Import(imp) => {
                let import_path = interner.resolve(imp.path);
                for binding in &imp.items {
                    let local_name = interner.resolve(binding.alias.unwrap_or(binding.name));
                    local_def_names.insert(binding.def_id.0, format!("import:{local_name}"));
                    let target = if imp.selective {
                        local_edges
                            .iter()
                            .find(|(edge_binding, _)| edge_binding == import_path)
                            .map(|(_, mod_id)| mod_id.clone())
                    } else {
                        local_edges
                            .iter()
                            .find(|(edge_binding, _)| {
                                edge_binding == local_name || edge_binding == import_path
                            })
                            .map(|(_, mod_id)| mod_id.clone())
                    };
                    let is_external_lib = target.is_none()
                        && expanded_library_imports.iter().any(|lib| {
                            if imp.selective {
                                lib.selective && lib.binding == import_path
                            } else {
                                !lib.selective
                                    && (lib.binding == local_name || lib.binding == import_path)
                            }
                        });
                    let entry = match target {
                        Some(target) if imp.selective => ImportTarget::Selective {
                            target,
                            export_name: interner.resolve(binding.name).to_owned(),
                        },
                        Some(target) => ImportTarget::Namespace { target },
                        None if is_external_lib => ImportTarget::ExternalLibrary,
                        None => ImportTarget::Unresolved {
                            binding: local_name.to_owned(),
                        },
                    };
                    import_bindings.insert(binding.def_id.0, entry);
                }
            }
            HirItemKind::Schema(schema) => {
                let sname = interner.resolve(schema.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("schema:{sname}"));
            }
            HirItemKind::Space(space) => {
                let sname = interner.resolve(space.name).to_owned();
                local_def_names.insert(item.def_id.0, format!("space:{sname}"));
                for axis in &space.axes {
                    let aname = interner.resolve(axis.name);
                    local_def_names.insert(axis.def_id.0, format!("space-axis:{sname}.{aname}"));
                }
                for method in &space.methods {
                    let mname = interner.resolve(method.name);
                    local_def_names
                        .insert(method.def_id.0, format!("space-method:{sname}.{mname}"));
                }
            }
        }
    }

    let mut bodies = ProviderTemplateBodies {
        module: logical.clone(),
        functions: BTreeMap::new(),
        field_walk_templates: BTreeMap::new(),
        generic_types: BTreeMap::new(),
        struct_field_defaults: BTreeMap::new(),
        param_defaults: BTreeMap::new(),
        constants: BTreeMap::new(),
    };

    for (name, func) in &functions_by_name {
        match hash_function_body(func, analysis, &local_def_names, &identity) {
            Ok((digest, _)) => {
                bodies
                    .functions
                    .insert(format!("fn:{name}"), digest.clone());
                if func.field_walk_template {
                    bodies
                        .field_walk_templates
                        .insert(name.clone(), func.body.as_ref().map(|_| digest));
                }
            }
            Err(_) => {
                if func.field_walk_template {
                    bodies.field_walk_templates.insert(name.clone(), None);
                }
            }
        }
        let mut pdefaults = BTreeMap::new();
        for param in &func.params {
            let pname = interner.resolve(param.name).to_owned();
            if let Some(default_expr) = &param.default {
                match hash_expr_body(default_expr, analysis, &local_def_names, &identity) {
                    Ok((d_digest, _)) => {
                        pdefaults.insert(pname, Some(d_digest));
                    }
                    Err(_) => {
                        pdefaults.insert(pname, None);
                    }
                }
            } else if param.optional && !param.sponte {
                pdefaults.insert(pname, None);
            }
        }
        if !pdefaults.is_empty() {
            bodies.param_defaults.insert(name.clone(), pdefaults);
        }
    }

    for (sname, strukt) in &structs_by_name {
        if !strukt.type_params.is_empty() {
            if let Ok((digest, _)) = hash_struct_body(strukt, analysis, &local_def_names, &identity)
            {
                bodies.generic_types.insert(sname.clone(), digest);
            }
        }
        let mut fdefaults = BTreeMap::new();
        for field in &strukt.fields {
            if let Some(init) = &field.init {
                let fname = interner.resolve(field.name).to_owned();
                match hash_expr_body(init, analysis, &local_def_names, &identity) {
                    Ok((d_digest, _)) => {
                        fdefaults.insert(fname, Some(d_digest));
                    }
                    Err(_) => {
                        fdefaults.insert(fname, None);
                    }
                }
            }
        }
        if !fdefaults.is_empty() {
            bodies
                .struct_field_defaults
                .insert(sname.clone(), fdefaults);
        }
    }

    for (ename, enm) in &enums_by_name {
        if !enm.type_params.is_empty() {
            if let Ok((digest, _)) = hash_enum_body(enm, analysis, &local_def_names, &identity) {
                bodies.generic_types.insert(ename.clone(), digest);
            }
        }
    }

    for (aname, alias) in &aliases_by_name {
        if !alias.type_params.is_empty() {
            if let Ok(digest) = hash_alias_body(alias, analysis, &identity) {
                bodies.generic_types.insert(aname.clone(), digest);
            }
        }
    }

    for (cname, constant) in &constants_by_name {
        if let Ok((digest, _)) =
            hash_expr_body(&constant.value, analysis, &local_def_names, &identity)
        {
            bodies.constants.insert(format!("const:{cname}"), digest);
        }
    }

    IndexedModule {
        logical,
        identity,
        analysis,
        local_def_names,
        functions_by_name,
        functions_by_def,
        methods_by_def,
        structs_by_name,
        enums_by_name,
        aliases_by_name,
        constants_by_def,
        import_bindings,
        bodies,
    }
}

/// Project a baseline [`PackageTemplateDeps`] against freshly analyzed local provider modules
/// during incremental planning (`#602`).
///
/// For each consumer module in `baseline`, refreshes `own_body_digest` and transitive
/// `helper_digests` for any dependency whose owning provider (or helper owner) appears in
/// `fresh_providers`. Missing, bodyless, or unhashable templates, defaults, or helpers attach
/// explicit [`TemplateMissReason`] entries so [`evaluate_package_template_reuse`] returns
/// [`TemplateReuseVerdict::ConservativeMiss`].
///
/// # Errors
///
/// Returns [`TemplateDepsError`] if a path cannot be normalized or a constructed record fails
/// self-validation.
#[allow(clippy::too_many_lines)]
pub fn project_template_deps_for_incremental(
    package: &PackageInstanceId,
    baseline: &PackageTemplateDeps,
    package_root: &std::path::Path,
    fresh_providers: &BTreeMap<
        ModuleId,
        (
            &std::path::Path,
            &AnalyzedModule,
            &[(String, ModuleId)],
            &[crate::LibraryImportBinding],
        ),
    >,
    policy_digest: Option<&Sha256Hex>,
) -> Result<PackageTemplateDeps, TemplateDepsError> {
    let mut fresh_indexed: BTreeMap<ModuleId, IndexedModule<'_>> = BTreeMap::new();
    let mut fresh_by_logical: BTreeMap<LogicalModuleId, ModuleId> = BTreeMap::new();
    let mut fresh_label_to_id: BTreeMap<String, ModuleId> = BTreeMap::new();

    for (mod_id, (path, analysis, local_edges, expanded_libs)) in fresh_providers {
        let rel = rel_path_string(package_root, path)?;
        let logical = LogicalModuleId::new(package.clone(), rel).map_err(|err| {
            TemplateDepsError::InvalidModuleIdentity {
                path: path.display().to_string(),
                detail: err.to_string(),
            }
        })?;
        let idx = index_module(logical.clone(), analysis, local_edges, expanded_libs);
        fresh_label_to_id.insert(logical.canonical_label(), mod_id.clone());
        fresh_by_logical.insert(logical, mod_id.clone());
        fresh_indexed.insert(mod_id.clone(), idx);
    }

    let mut projected_bodies = baseline.provider_bodies.clone();
    for idx in fresh_indexed.values() {
        projected_bodies.insert(idx.logical.clone(), idx.bodies.clone());
    }

    let mut projected_modules = BTreeMap::new();
    for (consumer_logical, base_mod) in &baseline.modules {
        if base_mod.has_conservative_miss() {
            projected_modules.insert(consumer_logical.clone(), base_mod.clone());
            continue;
        }
        let mut next_deps = Vec::with_capacity(base_mod.template_deps.len());
        let mut next_misses = Vec::new();

        for rec in &base_mod.template_deps {
            let mut key = rec.key.clone();
            if key.policy_digest.as_ref() != policy_digest {
                key.policy_digest = policy_digest.cloned();
                key.key_digest = key.compute_digest();
            }

            if let Some(provider_mod_id) = fresh_by_logical.get(&rec.key.provider) {
                let Some(provider_idx) = fresh_indexed.get(provider_mod_id) else {
                    next_misses.push(TemplateMissReason::UnresolvedProvider {
                        binding: rec.key.provider.canonical_label(),
                    });
                    continue;
                };
                match refresh_dep_from_live_provider(
                    rec,
                    key,
                    provider_mod_id,
                    provider_idx,
                    &fresh_indexed,
                ) {
                    Ok((updated, helper_misses)) => {
                        next_misses.extend(helper_misses);
                        next_deps.push(updated);
                    }
                    Err(miss) => next_misses.push(miss),
                }
            } else {
                // Provider itself was untouched, but verify whether any transitively referenced
                // helper belongs to a freshly analyzed module.
                let mut helper_digests = rec.helper_digests.clone();
                for (helper_key, digest) in &mut helper_digests {
                    let Some((owner_label, item_key)) = helper_key.split_once("::") else {
                        continue;
                    };
                    let Some(helper_mod_id) = fresh_label_to_id.get(owner_label) else {
                        continue;
                    };
                    let Some(helper_idx) = fresh_indexed.get(helper_mod_id) else {
                        continue;
                    };
                    match lookup_live_helper_digest(helper_idx, item_key) {
                        Ok(new_digest) => *digest = new_digest,
                        Err(detail) => {
                            next_misses.push(TemplateMissReason::UnresolvedHelperCallee {
                                provider: rec.key.provider.clone(),
                                export_name: rec.key.export_name.clone(),
                                detail,
                            });
                        }
                    }
                }
                next_deps.push(TemplateDepRecord::build(
                    key,
                    rec.own_body_digest.clone(),
                    helper_digests,
                )?);
            }
        }

        let built = ModuleTemplateDeps::build(
            consumer_logical.clone(),
            base_mod.ordinary_deps.clone(),
            next_deps,
            next_misses,
        )?;
        projected_modules.insert(consumer_logical.clone(), built);
    }

    PackageTemplateDeps::build(policy_digest.cloned(), projected_modules, projected_bodies)
}

fn refresh_dep_from_live_provider(
    base_rec: &TemplateDepRecord,
    key: TemplateInstantiationKey,
    provider_mod_id: &ModuleId,
    provider_idx: &IndexedModule<'_>,
    fresh_indexed: &BTreeMap<ModuleId, IndexedModule<'_>>,
) -> Result<(TemplateDepRecord, Vec<TemplateMissReason>), TemplateMissReason> {
    let provider_logical = &base_rec.key.provider;
    let export_name = &base_rec.key.export_name;

    let (own_digest, refs) = match base_rec.key.kind {
        TemplateDepKind::GenericFunction | TemplateDepKind::FieldWalkTemplate => {
            let Some(func) = provider_idx.functions_by_name.get(export_name).copied() else {
                return Err(TemplateMissReason::TemplateBodyUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                });
            };
            if func.body.is_none()
                || (base_rec.key.kind == TemplateDepKind::FieldWalkTemplate
                    && !func.field_walk_template)
            {
                return Err(TemplateMissReason::TemplateBodyUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                });
            }
            hash_function_body(
                func,
                provider_idx.analysis,
                &provider_idx.local_def_names,
                &provider_idx.identity,
            )
            .map_err(|detail| TemplateMissReason::UnsupportedSpecializationPath {
                provider: provider_logical.clone(),
                export_name: export_name.clone(),
                detail,
            })?
        }
        TemplateDepKind::GenericType => {
            if let Some(strukt) = provider_idx.structs_by_name.get(export_name).copied() {
                if strukt.type_params.is_empty() {
                    return Err(TemplateMissReason::TemplateBodyUnavailable {
                        provider: provider_logical.clone(),
                        export_name: export_name.clone(),
                    });
                }
                hash_struct_body(
                    strukt,
                    provider_idx.analysis,
                    &provider_idx.local_def_names,
                    &provider_idx.identity,
                )
                .map_err(|detail| {
                    TemplateMissReason::UnsupportedSpecializationPath {
                        provider: provider_logical.clone(),
                        export_name: export_name.clone(),
                        detail,
                    }
                })?
            } else if let Some(enm) = provider_idx.enums_by_name.get(export_name).copied() {
                if enm.type_params.is_empty() {
                    return Err(TemplateMissReason::TemplateBodyUnavailable {
                        provider: provider_logical.clone(),
                        export_name: export_name.clone(),
                    });
                }
                hash_enum_body(
                    enm,
                    provider_idx.analysis,
                    &provider_idx.local_def_names,
                    &provider_idx.identity,
                )
                .map_err(|detail| {
                    TemplateMissReason::UnsupportedSpecializationPath {
                        provider: provider_logical.clone(),
                        export_name: export_name.clone(),
                        detail,
                    }
                })?
            } else if let Some(alias) = provider_idx.aliases_by_name.get(export_name).copied() {
                if alias.type_params.is_empty() {
                    return Err(TemplateMissReason::TemplateBodyUnavailable {
                        provider: provider_logical.clone(),
                        export_name: export_name.clone(),
                    });
                }
                let digest = hash_alias_body(alias, provider_idx.analysis, &provider_idx.identity)
                    .map_err(|detail| TemplateMissReason::UnsupportedSpecializationPath {
                        provider: provider_logical.clone(),
                        export_name: export_name.clone(),
                        detail,
                    })?;
                (digest, BTreeSet::new())
            } else {
                return Err(TemplateMissReason::TemplateBodyUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                });
            }
        }
        TemplateDepKind::StructFieldDefault => {
            let member_name = base_rec.key.member_name.as_deref().unwrap_or("");
            let Some(strukt) = provider_idx.structs_by_name.get(export_name).copied() else {
                return Err(TemplateMissReason::DefaultExprUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                    member_name: member_name.to_owned(),
                });
            };
            let Some(field) = strukt
                .fields
                .iter()
                .find(|f| provider_idx.analysis.interner.resolve(f.name) == member_name)
            else {
                return Err(TemplateMissReason::DefaultExprUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                    member_name: member_name.to_owned(),
                });
            };
            let Some(init_expr) = &field.init else {
                return Err(TemplateMissReason::DefaultExprUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                    member_name: member_name.to_owned(),
                });
            };
            hash_expr_body(
                init_expr,
                provider_idx.analysis,
                &provider_idx.local_def_names,
                &provider_idx.identity,
            )
            .map_err(|detail| TemplateMissReason::UnsupportedSpecializationPath {
                provider: provider_logical.clone(),
                export_name: export_name.clone(),
                detail,
            })?
        }
        TemplateDepKind::ParamDefault => {
            let member_name = base_rec.key.member_name.as_deref().unwrap_or("");
            let Some(func) = provider_idx.functions_by_name.get(export_name).copied() else {
                return Err(TemplateMissReason::DefaultExprUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                    member_name: member_name.to_owned(),
                });
            };
            let Some(param) = func
                .params
                .iter()
                .find(|p| provider_idx.analysis.interner.resolve(p.name) == member_name)
            else {
                return Err(TemplateMissReason::DefaultExprUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                    member_name: member_name.to_owned(),
                });
            };
            let Some(default_expr) = &param.default else {
                return Err(TemplateMissReason::DefaultExprUnavailable {
                    provider: provider_logical.clone(),
                    export_name: export_name.clone(),
                    member_name: member_name.to_owned(),
                });
            };
            hash_expr_body(
                default_expr,
                provider_idx.analysis,
                &provider_idx.local_def_names,
                &provider_idx.identity,
            )
            .map_err(|detail| TemplateMissReason::UnsupportedSpecializationPath {
                provider: provider_logical.clone(),
                export_name: export_name.clone(),
                detail,
            })?
        }
    };

    let (helper_digests, helper_misses) = collect_transitive_helpers(
        provider_mod_id,
        refs,
        fresh_indexed,
        provider_logical,
        export_name,
    );
    let updated = TemplateDepRecord::build(key, own_digest, helper_digests).map_err(|err| {
        TemplateMissReason::InvalidRecord {
            detail: err.to_string(),
        }
    })?;
    Ok((updated, helper_misses))
}

fn lookup_live_helper_digest(idx: &IndexedModule<'_>, item_key: &str) -> Result<Sha256Hex, String> {
    if let Some(fname) = item_key.strip_prefix("fn:") {
        return idx
            .bodies
            .functions
            .get(item_key)
            .cloned()
            .ok_or_else(|| format!("helper function `fn:{fname}` missing or unhashable"));
    }
    if let Some(cname) = item_key.strip_prefix("const:") {
        return idx
            .bodies
            .constants
            .get(item_key)
            .cloned()
            .ok_or_else(|| format!("helper constant `const:{cname}` missing or unhashable"));
    }
    if let Some(rest) = item_key.strip_prefix("method:")
        && let Some((sname, mname)) = rest.split_once('.')
        && let Some(strukt) = idx.structs_by_name.get(sname)
        && let Some(method) = strukt
            .methods
            .iter()
            .find(|m| idx.analysis.interner.resolve(m.func.name) == mname)
    {
        return hash_function_body(
            &method.func,
            idx.analysis,
            &idx.local_def_names,
            &idx.identity,
        )
        .map(|(digest, _)| digest);
    }
    Err(format!("helper `{item_key}` unavailable"))
}

/// Resolve transitive private and public helper body digests reachable from a root set of local
/// `DefId`s inside `provider_mod`.
fn collect_transitive_helpers(
    start_mod: &ModuleId,
    initial_refs: BTreeSet<u32>,
    indexed: &BTreeMap<ModuleId, IndexedModule<'_>>,
    root_provider: &LogicalModuleId,
    root_export: &str,
) -> (BTreeMap<String, Sha256Hex>, Vec<TemplateMissReason>) {
    let mut helpers: BTreeMap<String, Sha256Hex> = BTreeMap::new();
    let mut miss_reasons: Vec<TemplateMissReason> = Vec::new();
    let mut visited: BTreeSet<(ModuleId, u32)> = BTreeSet::new();
    let mut worklist: Vec<(ModuleId, u32)> = initial_refs
        .into_iter()
        .map(|def_id| (start_mod.clone(), def_id))
        .collect();

    while let Some((cur_mod, def_id)) = worklist.pop() {
        if !visited.insert((cur_mod.clone(), def_id)) {
            continue;
        }
        let Some(idx) = indexed.get(&cur_mod) else {
            miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                provider: root_provider.clone(),
                export_name: root_export.to_owned(),
                detail: format!(
                    "referenced module `{}` not loaded",
                    cur_mod.segments.join("::")
                ),
            });
            continue;
        };

        if let Some((fname, func)) = idx.functions_by_def.get(&def_id) {
            let key = format!("{}::fn:{fname}", idx.logical.canonical_label());
            if func.body.is_none() {
                miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                    provider: root_provider.clone(),
                    export_name: root_export.to_owned(),
                    detail: format!("helper function `{key}` has no body"),
                });
                continue;
            }
            let (digest, next_refs) =
                match hash_function_body(func, idx.analysis, &idx.local_def_names, &idx.identity) {
                    Ok(pair) => pair,
                    Err(detail) => {
                        miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                            provider: root_provider.clone(),
                            export_name: root_export.to_owned(),
                            detail: format!(
                                "helper function `{key}` canonical hash failed: {detail}"
                            ),
                        });
                        continue;
                    }
                };
            helpers.insert(key, digest);
            for next in next_refs {
                if !visited.contains(&(cur_mod.clone(), next)) {
                    worklist.push((cur_mod.clone(), next));
                }
            }
        } else if let Some((sname, mname, func)) = idx.methods_by_def.get(&def_id) {
            let key = format!("{}::method:{sname}.{mname}", idx.logical.canonical_label());
            if func.body.is_none() {
                miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                    provider: root_provider.clone(),
                    export_name: root_export.to_owned(),
                    detail: format!("helper method `{key}` has no body"),
                });
                continue;
            }
            let (digest, next_refs) =
                match hash_function_body(func, idx.analysis, &idx.local_def_names, &idx.identity) {
                    Ok(pair) => pair,
                    Err(detail) => {
                        miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                            provider: root_provider.clone(),
                            export_name: root_export.to_owned(),
                            detail: format!(
                                "helper method `{key}` canonical hash failed: {detail}"
                            ),
                        });
                        continue;
                    }
                };
            helpers.insert(key, digest);
            for next in next_refs {
                if !visited.contains(&(cur_mod.clone(), next)) {
                    worklist.push((cur_mod.clone(), next));
                }
            }
        } else if let Some((cname, constant)) = idx.constants_by_def.get(&def_id) {
            let key = format!("{}::const:{cname}", idx.logical.canonical_label());
            let (digest, next_refs) = match hash_expr_body(
                &constant.value,
                idx.analysis,
                &idx.local_def_names,
                &idx.identity,
            ) {
                Ok(pair) => pair,
                Err(detail) => {
                    miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                        provider: root_provider.clone(),
                        export_name: root_export.to_owned(),
                        detail: format!("helper constant `{key}` canonical hash failed: {detail}"),
                    });
                    continue;
                }
            };
            helpers.insert(key, digest);
            for next in next_refs {
                if !visited.contains(&(cur_mod.clone(), next)) {
                    worklist.push((cur_mod.clone(), next));
                }
            }
        } else if let Some(import_target) = idx.import_bindings.get(&def_id) {
            match import_target {
                ImportTarget::Selective {
                    target,
                    export_name,
                } => {
                    if let Some(target_idx) = indexed.get(target) {
                        if let Some((target_def, _)) = target_idx
                            .functions_by_def
                            .iter()
                            .find(|(_, (name, _))| name == export_name)
                        {
                            worklist.push((target.clone(), *target_def));
                        } else if let Some((target_def, _)) = target_idx
                            .constants_by_def
                            .iter()
                            .find(|(_, (name, _))| name == export_name)
                        {
                            worklist.push((target.clone(), *target_def));
                        } else {
                            miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                                provider: root_provider.clone(),
                                export_name: root_export.to_owned(),
                                detail: format!(
                                    "imported helper `{}` missing in `{}`",
                                    export_name,
                                    target_idx.logical.canonical_label()
                                ),
                            });
                        }
                    } else {
                        miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                            provider: root_provider.clone(),
                            export_name: root_export.to_owned(),
                            detail: format!(
                                "imported helper module `{}` unavailable",
                                target.segments.join("::")
                            ),
                        });
                    }
                }
                ImportTarget::Namespace { .. } => {
                    // Namespace symbol itself is resolved at the enclosing Field/Call site.
                }
                ImportTarget::ExternalLibrary => {
                    miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                        provider: root_provider.clone(),
                        export_name: root_export.to_owned(),
                        detail: "template body references an external library helper".to_owned(),
                    });
                }
                ImportTarget::Unresolved { binding } => {
                    miss_reasons.push(TemplateMissReason::UnresolvedHelperCallee {
                        provider: root_provider.clone(),
                        export_name: root_export.to_owned(),
                        detail: format!("unresolved helper import binding `{binding}`"),
                    });
                }
            }
        }
    }

    (helpers, miss_reasons)
}

fn capture_consumer_deps(
    consumer_mod_id: &ModuleId,
    consumer: &IndexedModule<'_>,
    program: &AnalyzedProgram,
    indexed: &BTreeMap<ModuleId, IndexedModule<'_>>,
    policy_digest: Option<&Sha256Hex>,
) -> Result<ModuleTemplateDeps, TemplateDepsError> {
    let mut ordinary_deps: BTreeSet<LogicalModuleId> = BTreeSet::new();
    let mut template_deps: Vec<TemplateDepRecord> = Vec::new();
    let mut miss_reasons: Vec<TemplateMissReason> = Vec::new();

    // Map consumer-local imported nominal DefIds -> (target ModuleId, export name).
    let mut imported_nominals: BTreeMap<u32, (ModuleId, String)> = BTreeMap::new();
    let mut binding_to_module: BTreeMap<String, ModuleId> = BTreeMap::new();
    for (edge_binding, edge_target) in program.imports.local_edges(consumer_mod_id) {
        binding_to_module.insert(edge_binding.clone(), edge_target.clone());
    }
    for ns_sym in consumer.analysis.resolver.file_interface_namespaces() {
        let ns_name = consumer.analysis.interner.resolve(ns_sym);
        let Some(target_mod) = binding_to_module.get(ns_name).cloned() else {
            continue;
        };
        for ty_export in consumer
            .analysis
            .resolver
            .imported_file_type_exports(ns_sym)
        {
            let canon_sym = consumer
                .analysis
                .resolver
                .imported_export_canonical_name(ns_sym, ty_export.member);
            let member = consumer.analysis.interner.resolve(canon_sym).to_owned();
            imported_nominals.insert(ty_export.def_id.0, (target_mod.clone(), member));
        }
    }

    let mut scanner = ConsumerScanner {
        consumer,
        program,
        indexed,
        policy_digest,
        imported_nominals: &imported_nominals,
        ordinary_deps: &mut ordinary_deps,
        template_deps: &mut template_deps,
        miss_reasons: &mut miss_reasons,
        seen_types: BTreeSet::new(),
        in_callee_position: false,
        errors: Vec::new(),
    };
    scanner.visit_program(&consumer.analysis.hir);
    if let Some(entry) = &consumer.analysis.hir.entry {
        scanner.visit_block(entry);
    }
    if let Some(err) = scanner.errors.into_iter().next() {
        return Err(err);
    }

    ModuleTemplateDeps::build(
        consumer.logical.clone(),
        ordinary_deps,
        template_deps,
        miss_reasons,
    )
}

struct ConsumerScanner<'a, 'b> {
    consumer: &'a IndexedModule<'b>,
    program: &'a AnalyzedProgram,
    indexed: &'a BTreeMap<ModuleId, IndexedModule<'b>>,
    policy_digest: Option<&'a Sha256Hex>,
    imported_nominals: &'a BTreeMap<u32, (ModuleId, String)>,
    ordinary_deps: &'a mut BTreeSet<LogicalModuleId>,
    template_deps: &'a mut Vec<TemplateDepRecord>,
    miss_reasons: &'a mut Vec<TemplateMissReason>,
    seen_types: BTreeSet<u32>,
    in_callee_position: bool,
    errors: Vec<TemplateDepsError>,
}

impl<'a, 'b> ConsumerScanner<'a, 'b> {
    fn inspect_type(&mut self, ty_id: TypeId) {
        if !self.seen_types.insert(ty_id.0) {
            return;
        }
        let ty = self.consumer.analysis.types.get(ty_id).clone();
        match ty {
            Type::Applied(base, args) => {
                let base_ty = self.consumer.analysis.types.get(base).clone();
                let nominal_def = match base_ty {
                    Type::Struct(def) | Type::Enum(def) | Type::Alias(def, _) => Some(def),
                    _ => None,
                };
                if let Some(def_id) = nominal_def {
                    if let Some((target_mod, export_name)) =
                        self.imported_nominals.get(&def_id.0).cloned()
                    {
                        self.record_generic_type_use(&target_mod, &export_name, &args);
                    }
                }
                self.inspect_type(base);
                for arg in args {
                    if let AppliedArg::Type(inner) = arg {
                        self.inspect_type(inner);
                    }
                }
            }
            Type::Array(inner) | Type::Queue(inner) | Type::Stack(inner) => {
                self.inspect_type(inner);
            }
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => {
                self.inspect_type(element);
            }
            Type::Union(members) => {
                for m in members {
                    self.inspect_type(m);
                }
            }
            Type::Func(sig) => {
                for p in sig.params {
                    self.inspect_type(p.ty);
                }
                self.inspect_type(sig.ret);
                if let Some(err) = sig.err {
                    self.inspect_type(err);
                }
            }
            _ => {}
        }
    }

    fn record_generic_type_use(
        &mut self,
        target_mod: &ModuleId,
        export_name: &str,
        args: &[AppliedArg],
    ) {
        let Some(provider_idx) = self.indexed.get(target_mod) else {
            self.miss_reasons
                .push(TemplateMissReason::UnresolvedProvider {
                    binding: target_mod.segments.join("::"),
                });
            return;
        };
        let Some(own_digest) = provider_idx.bodies.generic_types.get(export_name).cloned() else {
            self.miss_reasons
                .push(TemplateMissReason::TemplateBodyUnavailable {
                    provider: provider_idx.logical.clone(),
                    export_name: export_name.to_owned(),
                });
            return;
        };

        let mut concrete_args = Vec::new();
        for arg in args {
            match applied_arg_to_witness(
                arg,
                &self.consumer.analysis.types,
                &self.consumer.analysis.interner,
                &self.consumer.analysis.resolver,
                &self.consumer.identity,
            ) {
                Ok(witness) => concrete_args.push(witness),
                Err(detail) => {
                    self.miss_reasons
                        .push(TemplateMissReason::UnsupportedSpecializationPath {
                            provider: provider_idx.logical.clone(),
                            export_name: export_name.to_owned(),
                            detail,
                        });
                    return;
                }
            }
        }

        let mut refs = BTreeSet::new();
        if let Some(strukt) = provider_idx.structs_by_name.get(export_name) {
            match hash_struct_body(
                strukt,
                provider_idx.analysis,
                &provider_idx.local_def_names,
                &provider_idx.identity,
            ) {
                Ok((_, r)) => refs.extend(r),
                Err(detail) => {
                    self.miss_reasons
                        .push(TemplateMissReason::UnsupportedSpecializationPath {
                            provider: provider_idx.logical.clone(),
                            export_name: export_name.to_owned(),
                            detail,
                        });
                    return;
                }
            }
        } else if let Some(enm) = provider_idx.enums_by_name.get(export_name) {
            match hash_enum_body(
                enm,
                provider_idx.analysis,
                &provider_idx.local_def_names,
                &provider_idx.identity,
            ) {
                Ok((_, r)) => refs.extend(r),
                Err(detail) => {
                    self.miss_reasons
                        .push(TemplateMissReason::UnsupportedSpecializationPath {
                            provider: provider_idx.logical.clone(),
                            export_name: export_name.to_owned(),
                            detail,
                        });
                    return;
                }
            }
        }

        let (helper_digests, helper_misses) = collect_transitive_helpers(
            target_mod,
            refs,
            self.indexed,
            &provider_idx.logical,
            export_name,
        );
        self.miss_reasons.extend(helper_misses);

        match TemplateInstantiationKey::build(
            provider_idx.logical.clone(),
            export_name.to_owned(),
            None,
            TemplateDepKind::GenericType,
            concrete_args,
            self.policy_digest.cloned(),
        )
        .and_then(|key| TemplateDepRecord::build(key, own_digest, helper_digests))
        {
            Ok(rec) => self.template_deps.push(rec),
            Err(err) => self.errors.push(err),
        }
    }

    fn resolve_callee(&self, callee: &HirExpression) -> Option<(ModuleId, String, Option<DefId>)> {
        match &callee.kind {
            HirExpressionKind::Path(def_id) => match self.consumer.import_bindings.get(&def_id.0) {
                Some(ImportTarget::Selective {
                    target,
                    export_name,
                }) => Some((target.clone(), export_name.clone(), Some(*def_id))),
                _ => None,
            },
            HirExpressionKind::Field(base, member) => {
                if let HirExpressionKind::Path(ns_def) = &base.kind {
                    if let Some(ImportTarget::Namespace { target }) =
                        self.consumer.import_bindings.get(&ns_def.0)
                    {
                        let name = self.consumer.analysis.interner.resolve(*member).to_owned();
                        return Some((target.clone(), name, None));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn record_imported_call(
        &mut self,
        call_expr: &HirExpression,
        target_mod: &ModuleId,
        export_name: &str,
        args: &[HirCallArg],
    ) {
        let Some(provider_idx) = self.indexed.get(target_mod) else {
            self.miss_reasons
                .push(TemplateMissReason::UnresolvedProvider {
                    binding: target_mod.segments.join("::"),
                });
            return;
        };
        let Some(provider_node) = self.program.nodes.get(target_mod) else {
            self.miss_reasons
                .push(TemplateMissReason::UnresolvedProvider {
                    binding: target_mod.segments.join("::"),
                });
            return;
        };

        let is_field_walk = provider_idx
            .bodies
            .field_walk_templates
            .contains_key(export_name)
            || provider_node
                .file_interface
                .field_walk_templates
                .contains_key(export_name);

        let func_opt = provider_idx.functions_by_name.get(export_name).copied();
        let is_generic_fn = func_opt.is_some_and(|f| !f.type_params.is_empty())
            || matches!(
                provider_node.file_interface.exports.get(export_name).map(|e| &e.kind),
                Some(FileExportKind::Function(sig)) if !sig.type_params.is_empty()
            );

        if is_field_walk || is_generic_fn {
            let kind = if is_field_walk {
                TemplateDepKind::FieldWalkTemplate
            } else {
                TemplateDepKind::GenericFunction
            };

            let Some(func) = func_opt else {
                self.miss_reasons
                    .push(TemplateMissReason::TemplateBodyUnavailable {
                        provider: provider_idx.logical.clone(),
                        export_name: export_name.to_owned(),
                    });
                return;
            };
            if func.body.is_none() {
                self.miss_reasons
                    .push(TemplateMissReason::TemplateBodyUnavailable {
                        provider: provider_idx.logical.clone(),
                        export_name: export_name.to_owned(),
                    });
                return;
            }
            if is_field_walk
                && matches!(
                    provider_node
                        .file_interface
                        .field_walk_templates
                        .get(export_name),
                    Some(None)
                )
            {
                self.miss_reasons
                    .push(TemplateMissReason::TemplateBodyUnavailable {
                        provider: provider_idx.logical.clone(),
                        export_name: export_name.to_owned(),
                    });
                return;
            }

            // Extract concrete type/size/policy witnesses from ResolvedGenericCall keyed by HirId.
            let concrete_args = match extract_call_witnesses(
                call_expr,
                self.consumer.analysis,
                &self.consumer.identity,
            ) {
                Ok(witnesses) => witnesses,
                Err(detail) => {
                    self.miss_reasons
                        .push(TemplateMissReason::UnsupportedSpecializationPath {
                            provider: provider_idx.logical.clone(),
                            export_name: export_name.to_owned(),
                            detail,
                        });
                    return;
                }
            };

            let (own_digest, refs) = match hash_function_body(
                func,
                provider_idx.analysis,
                &provider_idx.local_def_names,
                &provider_idx.identity,
            ) {
                Ok(pair) => pair,
                Err(detail) => {
                    self.miss_reasons
                        .push(TemplateMissReason::UnsupportedSpecializationPath {
                            provider: provider_idx.logical.clone(),
                            export_name: export_name.to_owned(),
                            detail,
                        });
                    return;
                }
            };
            let (helper_digests, helper_misses) = collect_transitive_helpers(
                target_mod,
                refs,
                self.indexed,
                &provider_idx.logical,
                export_name,
            );
            self.miss_reasons.extend(helper_misses);

            match TemplateInstantiationKey::build(
                provider_idx.logical.clone(),
                export_name.to_owned(),
                None,
                kind,
                concrete_args,
                self.policy_digest.cloned(),
            )
            .and_then(|key| TemplateDepRecord::build(key, own_digest, helper_digests))
            {
                Ok(rec) => self.template_deps.push(rec),
                Err(err) => self.errors.push(err),
            }
        } else {
            // Non-template ordinary function: record as ordinary declaration-only dependency.
            self.ordinary_deps.insert(provider_idx.logical.clone());
        }

        // Check for omitted defaulted parameters independently of template/ordinary status.
        if let Some(func) = func_opt {
            if args.len() < func.params.len() {
                for param in func.params.iter().skip(args.len()) {
                    let pname = provider_idx
                        .analysis
                        .interner
                        .resolve(param.name)
                        .to_owned();
                    if let Some(default_expr) = &param.default {
                        let (own_digest, refs) = match hash_expr_body(
                            default_expr,
                            provider_idx.analysis,
                            &provider_idx.local_def_names,
                            &provider_idx.identity,
                        ) {
                            Ok(pair) => pair,
                            Err(detail) => {
                                self.miss_reasons.push(
                                    TemplateMissReason::UnsupportedSpecializationPath {
                                        provider: provider_idx.logical.clone(),
                                        export_name: export_name.to_owned(),
                                        detail,
                                    },
                                );
                                continue;
                            }
                        };
                        let (helper_digests, helper_misses) = collect_transitive_helpers(
                            target_mod,
                            refs,
                            self.indexed,
                            &provider_idx.logical,
                            export_name,
                        );
                        self.miss_reasons.extend(helper_misses);
                        match TemplateInstantiationKey::build(
                            provider_idx.logical.clone(),
                            export_name.to_owned(),
                            Some(pname),
                            TemplateDepKind::ParamDefault,
                            Vec::new(),
                            self.policy_digest.cloned(),
                        )
                        .and_then(|key| TemplateDepRecord::build(key, own_digest, helper_digests))
                        {
                            Ok(rec) => self.template_deps.push(rec),
                            Err(err) => self.errors.push(err),
                        }
                    } else if param.optional && !param.sponte {
                        self.miss_reasons
                            .push(TemplateMissReason::DefaultExprUnavailable {
                                provider: provider_idx.logical.clone(),
                                export_name: export_name.to_owned(),
                                member_name: pname,
                            });
                    }
                }
            }
        }
    }

    fn nominal_owner_def(&self, ty_id: TypeId) -> Option<DefId> {
        match self.consumer.analysis.types.get(ty_id) {
            Type::Struct(def_id) | Type::Enum(def_id) => Some(*def_id),
            Type::Applied(base, _) => self.nominal_owner_def(*base),
            Type::Alias(_, inner) => self.nominal_owner_def(*inner),
            _ => None,
        }
    }

    fn record_struct_literal_names(&mut self, struct_def_id: DefId, supplied: &BTreeSet<String>) {
        let Some((target_mod, export_name)) = self.imported_nominals.get(&struct_def_id.0).cloned()
        else {
            return;
        };
        let Some(provider_idx) = self.indexed.get(&target_mod) else {
            self.miss_reasons
                .push(TemplateMissReason::UnresolvedProvider {
                    binding: target_mod.segments.join("::"),
                });
            return;
        };
        let Some(strukt) = provider_idx.structs_by_name.get(&export_name) else {
            return;
        };

        let mut used_any_default = false;
        for field in &strukt.fields {
            let fname = provider_idx
                .analysis
                .interner
                .resolve(field.name)
                .to_owned();
            if supplied.contains(&fname) {
                continue;
            }
            if let Some(init_expr) = &field.init {
                used_any_default = true;
                let (own_digest, refs) = match hash_expr_body(
                    init_expr,
                    provider_idx.analysis,
                    &provider_idx.local_def_names,
                    &provider_idx.identity,
                ) {
                    Ok(pair) => pair,
                    Err(detail) => {
                        self.miss_reasons
                            .push(TemplateMissReason::UnsupportedSpecializationPath {
                                provider: provider_idx.logical.clone(),
                                export_name: export_name.clone(),
                                detail,
                            });
                        continue;
                    }
                };
                let (helper_digests, helper_misses) = collect_transitive_helpers(
                    &target_mod,
                    refs,
                    self.indexed,
                    &provider_idx.logical,
                    &export_name,
                );
                self.miss_reasons.extend(helper_misses);
                match TemplateInstantiationKey::build(
                    provider_idx.logical.clone(),
                    export_name.clone(),
                    Some(fname),
                    TemplateDepKind::StructFieldDefault,
                    Vec::new(),
                    self.policy_digest.cloned(),
                )
                .and_then(|key| TemplateDepRecord::build(key, own_digest, helper_digests))
                {
                    Ok(rec) => self.template_deps.push(rec),
                    Err(err) => self.errors.push(err),
                }
            }
        }
        if !used_any_default {
            self.ordinary_deps.insert(provider_idx.logical.clone());
        }
    }

    fn record_struct_literal(
        &mut self,
        struct_def_id: DefId,
        supplied_fields: &[(Symbol, HirExpression)],
    ) {
        let supplied: BTreeSet<String> = supplied_fields
            .iter()
            .map(|(sym, _)| self.consumer.analysis.interner.resolve(*sym).to_owned())
            .collect();
        self.record_struct_literal_names(struct_def_id, &supplied);
    }

    fn record_ascribed_struct_literal(&mut self, target: TypeId, entries: &[HirObjectField]) {
        self.inspect_type(target);
        let Some(owner_def) = self.nominal_owner_def(target) else {
            return;
        };
        let mut supplied = BTreeSet::new();
        for entry in entries {
            match &entry.key {
                HirObjectKey::Ident(sym) | HirObjectKey::String(sym) => {
                    supplied.insert(self.consumer.analysis.interner.resolve(*sym).to_owned());
                }
                HirObjectKey::Spread(_) => {
                    // Copy-with-changes (`ex source`): omitted fields copy from `source`, not defaults.
                    return;
                }
                HirObjectKey::Computed(_) => {
                    if let Some((target_mod, export_name)) =
                        self.imported_nominals.get(&owner_def.0).cloned()
                    {
                        if let Some(provider_idx) = self.indexed.get(&target_mod) {
                            self.miss_reasons.push(
                                TemplateMissReason::UnsupportedSpecializationPath {
                                    provider: provider_idx.logical.clone(),
                                    export_name,
                                    detail: "computed field key in imported struct literal"
                                        .to_owned(),
                                },
                            );
                        }
                    }
                    return;
                }
            }
        }
        self.record_struct_literal_names(owner_def, &supplied);
    }

    fn check_non_callee_template_ref(&mut self, target_mod: &ModuleId, export_name: &str) {
        let Some(provider_idx) = self.indexed.get(target_mod) else {
            return;
        };
        let Some(provider_node) = self.program.nodes.get(target_mod) else {
            return;
        };
        let is_template = provider_idx
            .bodies
            .field_walk_templates
            .contains_key(export_name)
            || provider_idx
                .functions_by_name
                .get(export_name)
                .is_some_and(|f| !f.type_params.is_empty())
            || matches!(
                provider_node.file_interface.exports.get(export_name).map(|e| &e.kind),
                Some(FileExportKind::Function(sig)) if !sig.type_params.is_empty()
            );
        if is_template {
            self.miss_reasons
                .push(TemplateMissReason::UnsupportedSpecializationPath {
                    provider: provider_idx.logical.clone(),
                    export_name: export_name.to_owned(),
                    detail: "template referenced outside a direct call site".to_owned(),
                });
        }
    }
}

impl HirVisitor for ConsumerScanner<'_, '_> {
    fn visit_param(&mut self, param: &HirParam) {
        self.inspect_type(param.ty);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(ty) = local.ty {
            self.inspect_type(ty);
        }
        walk_local(self, local);
    }

    fn visit_field(&mut self, field: &HirField) {
        self.inspect_type(field.ty);
        walk_field(self, field);
    }

    fn visit_function(&mut self, function: &HirFunction) {
        if let Some(ret) = function.ret_ty {
            self.inspect_type(ret);
        }
        if let Some(err) = function.err_ty {
            self.inspect_type(err);
        }
        walk_function(self, function);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            self.inspect_type(ty);
        }
        let was_callee = self.in_callee_position;
        self.in_callee_position = false;

        match &expr.kind {
            HirExpressionKind::Call(callee, _, args, _) => {
                if let Some((target_mod, export_name, _)) = self.resolve_callee(callee) {
                    self.record_imported_call(expr, &target_mod, &export_name, args);
                    // Visit arguments only; callee was handled as direct call site.
                    for arg in args {
                        self.visit_expr(&arg.expr);
                    }
                    self.in_callee_position = was_callee;
                    return;
                }
                self.in_callee_position = true;
                self.visit_expr(callee);
                self.in_callee_position = false;
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                self.in_callee_position = was_callee;
                return;
            }
            HirExpressionKind::MethodCall(receiver, method_sym, _, args, _) => {
                if let HirExpressionKind::Path(ns_def) = &receiver.kind {
                    if let Some(ImportTarget::Namespace { target }) =
                        self.consumer.import_bindings.get(&ns_def.0)
                    {
                        let name = self
                            .consumer
                            .analysis
                            .interner
                            .resolve(*method_sym)
                            .to_owned();
                        self.record_imported_call(expr, target, &name, args);
                        for arg in args {
                            self.visit_expr(&arg.expr);
                        }
                        self.in_callee_position = was_callee;
                        return;
                    }
                }
            }
            HirExpressionKind::Struct(def_id, fields) => {
                self.record_struct_literal(*def_id, fields);
            }
            HirExpressionKind::Ascribe {
                target,
                entries: Some(entries),
                ..
            } => {
                self.record_ascribed_struct_literal(*target, entries);
            }
            HirExpressionKind::Path(def_id) if !was_callee => {
                if let Some(ImportTarget::Selective {
                    target,
                    export_name,
                }) = self.consumer.import_bindings.get(&def_id.0)
                {
                    self.check_non_callee_template_ref(target, export_name);
                } else if let Some(ImportTarget::Unresolved { binding }) =
                    self.consumer.import_bindings.get(&def_id.0)
                {
                    self.miss_reasons
                        .push(TemplateMissReason::UnresolvedProvider {
                            binding: binding.clone(),
                        });
                }
            }
            HirExpressionKind::Field(base, member) if !was_callee => {
                if let HirExpressionKind::Path(ns_def) = &base.kind {
                    if let Some(ImportTarget::Namespace { target }) =
                        self.consumer.import_bindings.get(&ns_def.0)
                    {
                        let name = self.consumer.analysis.interner.resolve(*member).to_owned();
                        self.check_non_callee_template_ref(target, &name);
                        self.in_callee_position = was_callee;
                        return;
                    }
                }
            }
            _ => {}
        }

        walk_expr(self, expr);
        self.in_callee_position = was_callee;
    }
}

fn extract_call_witnesses(
    call_expr: &HirExpression,
    analysis: &AnalyzedModule,
    identity: &InterfaceLibraryIdentity,
) -> Result<Vec<ConcreteArgWitness>, String> {
    let Some(row) =
        find_resolved_generic_call(&analysis.types.resolved_generic_calls, None, call_expr.id)
    else {
        return Err("missing ResolvedGenericCall witness row for generic call site".to_owned());
    };
    let mut out = Vec::with_capacity(row.bindings.len());
    for binding in &row.bindings {
        let witness = match binding.witness {
            GenericWitness::Type(ty_id) => type_to_concrete_witness(
                ty_id,
                &analysis.types,
                &analysis.interner,
                &analysis.resolver,
                identity,
            )?,
            GenericWitness::Size(idx_id) => {
                size_to_concrete_witness(idx_id, &analysis.types, &analysis.interner)?
            }
            GenericWitness::Policy(policy) => {
                policy_to_concrete_witness(policy, &analysis.interner)?
            }
        };
        out.push(witness);
    }
    Ok(out)
}

fn applied_arg_to_witness(
    arg: &AppliedArg,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    identity: &InterfaceLibraryIdentity,
) -> Result<ConcreteArgWitness, String> {
    match arg {
        AppliedArg::Type(ty_id) => {
            type_to_concrete_witness(*ty_id, types, interner, resolver, identity)
        }
        AppliedArg::Size(idx_id) => size_to_concrete_witness(*idx_id, types, interner),
        AppliedArg::Policy(policy) => policy_to_concrete_witness(*policy, interner),
    }
}

fn type_to_concrete_witness(
    ty_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    identity: &InterfaceLibraryIdentity,
) -> Result<ConcreteArgWitness, String> {
    if matches!(
        types.get(ty_id),
        Type::Param(_)
            | Type::Infer(_)
            | Type::Primitive(radix_types::Primitive::Unknown)
            | Type::Error
    ) {
        return Err("uninstantiated or inferred type witness at call site".to_owned());
    }
    let snapshot =
        snapshot_interface_type_with_identity(ty_id, types, interner, resolver, Some(identity))
            .map_err(|err| format!("unsupported type witness: {err:?}"))?;
    let json = serde_json::to_string(&snapshot)
        .map_err(|err| format!("failed to encode type witness: {err}"))?;
    Ok(ConcreteArgWitness::Type(json))
}

fn size_to_concrete_witness(
    idx_id: IndexId,
    types: &TypeTable,
    interner: &Interner,
) -> Result<ConcreteArgWitness, String> {
    let text = format_concrete_index(idx_id, types, interner)?;
    Ok(ConcreteArgWitness::Size(text))
}

fn format_concrete_index(
    idx_id: IndexId,
    types: &TypeTable,
    interner: &Interner,
) -> Result<String, String> {
    match types.get_index(idx_id) {
        IndexExpr::Literal(val) => Ok(format!("lit:{val}")),
        IndexExpr::Param(sym) => Err(format!(
            "uninstantiated size parameter `{}`",
            interner.resolve(*sym)
        )),
        IndexExpr::Infer(_) => Err("unresolved size inference variable".to_owned()),
        IndexExpr::Runtime(_) => {
            Err("runtime extent is not a concrete compile-time size".to_owned())
        }
        IndexExpr::Unspecified => Err("unspecified size expression".to_owned()),
        IndexExpr::LengthRange {
            min,
            max,
            inclusive,
        } => Ok(format!("range:{min}:{max:?}:{inclusive}")),
        IndexExpr::Affine { base, offset } => {
            let b = format_concrete_index(*base, types, interner)?;
            Ok(format!("affine:({b})+{offset}"))
        }
        IndexExpr::Divide { numerator, divisor } => {
            let n = format_concrete_index(*numerator, types, interner)?;
            Ok(format!("div:({n})/{divisor}"))
        }
        IndexExpr::Tuple(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                parts.push(format_concrete_index(*item, types, interner)?);
            }
            Ok(format!("tuple:[{}]", parts.join(",")))
        }
        IndexExpr::Add { lhs, rhs } => {
            let l = format_concrete_index(*lhs, types, interner)?;
            let r = format_concrete_index(*rhs, types, interner)?;
            Ok(format!("add:({l})+({r})"))
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let l = format_concrete_index(*lhs, types, interner)?;
            let r = format_concrete_index(*rhs, types, interner)?;
            Ok(format!("sub:({l})-({r})"))
        }
        IndexExpr::Scale { base, factor } => {
            let b = format_concrete_index(*base, types, interner)?;
            Ok(format!("scale:({b})*{factor}"))
        }
    }
}

fn policy_to_concrete_witness(
    policy: GenericPolicyArg,
    interner: &Interner,
) -> Result<ConcreteArgWitness, String> {
    match policy {
        GenericPolicyArg::Policy(sym) => {
            Ok(ConcreteArgWitness::Policy(interner.resolve(sym).to_owned()))
        }
        GenericPolicyArg::Param(sym) => Err(format!(
            "uninstantiated policy parameter `{}`",
            interner.resolve(sym)
        )),
        GenericPolicyArg::Infer(_) => Err("unresolved policy inference variable".to_owned()),
    }
}

// ---------------------------------------------------------------------------
// Canonical, span-free, arena-independent HIR body hashing
// ---------------------------------------------------------------------------

fn hash_type_canonical(
    hasher: &mut handroll::Sha256,
    ty_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    identity: &InterfaceLibraryIdentity,
) -> Result<(), String> {
    let snapshot =
        snapshot_interface_type_with_identity(ty_id, types, interner, resolver, Some(identity))
            .map_err(|err| format!("non-canonicalizable type in template body: {err:?}"))?;
    let json = serde_json::to_string(&snapshot)
        .map_err(|err| format!("failed to encode canonical type snapshot: {err}"))?;
    hasher.update(&[1u8]);
    hash_len_prefixed_str(hasher, &json);
    Ok(())
}

fn hash_function_body(
    func: &HirFunction,
    analysis: &AnalyzedModule,
    local_def_names: &BTreeMap<u32, String>,
    identity: &InterfaceLibraryIdentity,
) -> Result<(Sha256Hex, BTreeSet<u32>), String> {
    let mut ctx = BodyHashCtx::new(analysis, local_def_names, identity);
    ctx.hasher.update(TEMPLATE_BODY_DOMAIN_V1);
    ctx.tag("fn");
    ctx.str(analysis.interner.resolve(func.name));
    ctx.bools(&[
        func.is_async,
        func.is_generator,
        func.is_capturing,
        func.is_pure,
        func.is_readonly,
        func.is_static,
        func.is_kernel,
        func.field_walk_template,
    ]);
    ctx.usize(func.type_params.len());
    for tp in &func.type_params {
        hash_type_param(&mut ctx, tp);
    }
    ctx.usize(func.params.len());
    for param in &func.params {
        ctx.visit_param(param);
    }
    ctx.opt_type(func.ret_ty);
    ctx.opt_type(func.err_ty);
    match &func.body {
        Some(body) => {
            ctx.bool(true);
            ctx.visit_block(body);
        }
        None => ctx.bool(false),
    }
    ctx.finish()
}

fn hash_struct_body(
    strukt: &HirStruct,
    analysis: &AnalyzedModule,
    local_def_names: &BTreeMap<u32, String>,
    identity: &InterfaceLibraryIdentity,
) -> Result<(Sha256Hex, BTreeSet<u32>), String> {
    let mut ctx = BodyHashCtx::new(analysis, local_def_names, identity);
    ctx.hasher.update(TEMPLATE_BODY_DOMAIN_V1);
    ctx.tag("struct");
    ctx.str(analysis.interner.resolve(strukt.name));
    ctx.usize(strukt.type_params.len());
    for tp in &strukt.type_params {
        hash_type_param(&mut ctx, tp);
    }
    ctx.usize(strukt.fields.len());
    for field in &strukt.fields {
        ctx.visit_field(field);
    }
    ctx.usize(strukt.methods.len());
    for method in &strukt.methods {
        ctx.visit_method(method);
    }
    ctx.finish()
}

fn hash_enum_body(
    enm: &HirEnum,
    analysis: &AnalyzedModule,
    local_def_names: &BTreeMap<u32, String>,
    identity: &InterfaceLibraryIdentity,
) -> Result<(Sha256Hex, BTreeSet<u32>), String> {
    let mut ctx = BodyHashCtx::new(analysis, local_def_names, identity);
    ctx.hasher.update(TEMPLATE_BODY_DOMAIN_V1);
    ctx.tag("enum");
    ctx.str(analysis.interner.resolve(enm.name));
    ctx.usize(enm.type_params.len());
    for tp in &enm.type_params {
        hash_type_param(&mut ctx, tp);
    }
    ctx.usize(enm.commune_fields.len());
    for field in &enm.commune_fields {
        ctx.tag("variant_field");
        ctx.str(analysis.interner.resolve(field.name));
        ctx.ty(field.ty);
    }
    ctx.usize(enm.variants.len());
    for variant in &enm.variants {
        ctx.str(analysis.interner.resolve(variant.name));
        ctx.usize(variant.fields.len());
        for field in &variant.fields {
            ctx.tag("variant_field");
            ctx.str(analysis.interner.resolve(field.name));
            ctx.ty(field.ty);
        }
    }
    ctx.finish()
}

fn hash_alias_body(
    alias: &HirTypeAlias,
    analysis: &AnalyzedModule,
    identity: &InterfaceLibraryIdentity,
) -> Result<Sha256Hex, String> {
    let empty = BTreeMap::new();
    let mut ctx = BodyHashCtx::new(analysis, &empty, identity);
    ctx.hasher.update(TEMPLATE_BODY_DOMAIN_V1);
    ctx.tag("alias");
    ctx.str(analysis.interner.resolve(alias.name));
    ctx.usize(alias.type_params.len());
    for tp in &alias.type_params {
        hash_type_param(&mut ctx, tp);
    }
    ctx.ty(alias.ty);
    ctx.finish().map(|(digest, _)| digest)
}

fn hash_expr_body(
    expr: &HirExpression,
    analysis: &AnalyzedModule,
    local_def_names: &BTreeMap<u32, String>,
    identity: &InterfaceLibraryIdentity,
) -> Result<(Sha256Hex, BTreeSet<u32>), String> {
    let mut ctx = BodyHashCtx::new(analysis, local_def_names, identity);
    ctx.hasher.update(TEMPLATE_BODY_DOMAIN_V1);
    ctx.tag("expr_root");
    ctx.visit_expr(expr);
    ctx.finish()
}

fn hash_type_param(ctx: &mut BodyHashCtx<'_>, tp: &HirTypeParam) {
    ctx.str(ctx.analysis.interner.resolve(tp.name));
    let kind_tag = match tp.kind {
        GenericParamKind::Type => "type",
        GenericParamKind::Size => "size",
        GenericParamKind::Policy => "policy",
    };
    ctx.str(kind_tag);
    match &tp.constraint {
        HirTypeParamConstraint::Any => ctx.tag("c_any"),
        HirTypeParamConstraint::OneOf(tys) => {
            ctx.tag("c_one_of");
            ctx.usize(tys.len());
            for ty in tys {
                ctx.ty(*ty);
            }
        }
        HirTypeParamConstraint::Implements(contracts) => {
            ctx.tag("c_implements");
            ctx.usize(contracts.len());
            for contract in contracts {
                match snapshot_contract_ref_with_identity(
                    contract,
                    &ctx.analysis.types,
                    &ctx.analysis.interner,
                    &ctx.analysis.resolver,
                    Some(ctx.identity),
                ) {
                    Ok(snapshot) => match serde_json::to_string(&snapshot) {
                        Ok(json) => ctx.str(&json),
                        Err(err) => ctx.record_error(format!(
                            "failed to encode canonical contract constraint: {err}"
                        )),
                    },
                    Err(err) => ctx.record_error(format!(
                        "non-canonicalizable contract constraint in template body: {err:?}"
                    )),
                }
            }
        }
        HirTypeParamConstraint::Float => ctx.tag("c_float"),
        HirTypeParamConstraint::Signed => ctx.tag("c_signed"),
        HirTypeParamConstraint::Unsigned => ctx.tag("c_unsigned"),
        HirTypeParamConstraint::Bits => ctx.tag("c_bits"),
        HirTypeParamConstraint::Word => ctx.tag("c_word"),
        HirTypeParamConstraint::Page => ctx.tag("c_page"),
        HirTypeParamConstraint::Decimal => ctx.tag("c_decimal"),
    }
    match &tp.default {
        Some(default) => {
            ctx.bool(true);
            match default {
                SemanticGenericParamDefault::Type(ty) => {
                    ctx.tag("d_type");
                    ctx.ty(*ty);
                }
                SemanticGenericParamDefault::Size(val) => {
                    ctx.tag("d_size");
                    ctx.hasher.update(&val.to_be_bytes());
                }
                SemanticGenericParamDefault::PolicyName(sym) => {
                    ctx.tag("d_policy_name");
                    ctx.str(ctx.analysis.interner.resolve(*sym));
                }
                SemanticGenericParamDefault::Policy(arg) => {
                    ctx.tag("d_policy");
                    match arg {
                        GenericPolicyArg::Policy(sym) => {
                            ctx.tag("pol_concrete");
                            ctx.str(ctx.analysis.interner.resolve(*sym));
                        }
                        GenericPolicyArg::Param(sym) => {
                            ctx.tag("pol_param");
                            ctx.str(ctx.analysis.interner.resolve(*sym));
                        }
                        GenericPolicyArg::Infer(_) => {
                            ctx.record_error(
                                "unsolved policy inference variable in generic param default"
                                    .to_owned(),
                            );
                        }
                    }
                }
            }
        }
        None => ctx.bool(false),
    }
    match &tp.domain {
        Some(HirTypeParamDomain::Named { enum_name, members }) => {
            ctx.bool(true);
            ctx.tag("dom_named");
            ctx.str(ctx.analysis.interner.resolve(*enum_name));
            ctx.usize(members.len());
            for member in members {
                ctx.str(ctx.analysis.interner.resolve(*member));
            }
        }
        Some(HirTypeParamDomain::Members(members)) => {
            ctx.bool(true);
            ctx.tag("dom_members");
            ctx.usize(members.len());
            for member in members {
                ctx.str(ctx.analysis.interner.resolve(*member));
            }
        }
        None => ctx.bool(false),
    }
}

struct BodyHashCtx<'a> {
    analysis: &'a AnalyzedModule,
    local_def_names: &'a BTreeMap<u32, String>,
    identity: &'a InterfaceLibraryIdentity,
    hasher: handroll::Sha256,
    local_slots: BTreeMap<u32, u32>,
    next_slot: u32,
    refs: BTreeSet<u32>,
    canonical_error: Option<String>,
}

impl<'a> BodyHashCtx<'a> {
    fn new(
        analysis: &'a AnalyzedModule,
        local_def_names: &'a BTreeMap<u32, String>,
        identity: &'a InterfaceLibraryIdentity,
    ) -> Self {
        Self {
            analysis,
            local_def_names,
            identity,
            hasher: handroll::Sha256::new(),
            local_slots: BTreeMap::new(),
            next_slot: 0,
            refs: BTreeSet::new(),
            canonical_error: None,
        }
    }

    fn record_error(&mut self, detail: String) {
        if self.canonical_error.is_none() {
            self.canonical_error = Some(detail);
        }
    }

    fn finish(self) -> Result<(Sha256Hex, BTreeSet<u32>), String> {
        if let Some(err) = self.canonical_error {
            return Err(err);
        }
        Ok((Sha256Hex::from_hasher(self.hasher), self.refs))
    }

    fn tag(&mut self, value: &str) {
        self.hasher.update(&[0xA0]);
        hash_len_prefixed_str(&mut self.hasher, value);
    }

    fn str(&mut self, value: &str) {
        hash_len_prefixed_str(&mut self.hasher, value);
    }

    fn bool(&mut self, value: bool) {
        self.hasher.update(&[u8::from(value)]);
    }

    fn bools(&mut self, values: &[bool]) {
        for value in values {
            self.bool(*value);
        }
    }

    fn usize(&mut self, value: usize) {
        self.hasher.update(&(value as u64).to_be_bytes());
    }

    fn ty(&mut self, ty_id: TypeId) {
        if let Err(err) = hash_type_canonical(
            &mut self.hasher,
            ty_id,
            &self.analysis.types,
            &self.analysis.interner,
            &self.analysis.resolver,
            self.identity,
        ) {
            self.record_error(err);
        }
    }

    fn opt_type(&mut self, ty_id: Option<TypeId>) {
        match ty_id {
            Some(ty) => {
                self.bool(true);
                self.ty(ty);
            }
            None => self.bool(false),
        }
    }

    fn index(&mut self, idx_id: IndexId) {
        match format_concrete_index(idx_id, &self.analysis.types, &self.analysis.interner) {
            Ok(text) => self.str(&text),
            Err(err) => {
                self.record_error(format!("non-canonicalizable index in template body: {err}"))
            }
        }
    }

    fn bind_def(&mut self, def_id: DefId, name: Symbol) {
        let slot = *self.local_slots.entry(def_id.0).or_insert_with(|| {
            let s = self.next_slot;
            self.next_slot = self.next_slot.saturating_add(1);
            s
        });
        self.tag("bind");
        self.hasher.update(&slot.to_be_bytes());
        self.str(self.analysis.interner.resolve(name));
    }

    fn ref_def(&mut self, def_id: DefId) {
        if let Some(slot) = self.local_slots.get(&def_id.0).copied() {
            self.tag("lref");
            self.hasher.update(&slot.to_be_bytes());
        } else if let Some(name) = self.local_def_names.get(&def_id.0) {
            self.refs.insert(def_id.0);
            self.tag("gref");
            self.str(name);
        } else {
            self.refs.insert(def_id.0);
            self.tag("uref");
            self.hasher.update(&def_id.0.to_be_bytes());
        }
    }

    fn hash_arg_marker(&mut self, marker: HirArgMarker) {
        let label = match marker {
            HirArgMarker::Ref => "ref",
            HirArgMarker::Mut => "mut",
            HirArgMarker::Own => "own",
            HirArgMarker::Copy => "copy",
            HirArgMarker::Axis => "axis",
        };
        self.tag("arg_marker");
        self.str(label);
    }

    fn hash_call_args_meta(&mut self, args: &[HirCallArg]) {
        self.usize(args.len());
        for arg in args {
            self.bool(arg.spread);
            if let Some(name) = arg.name {
                self.bool(true);
                self.str(self.analysis.interner.resolve(name));
            } else {
                self.bool(false);
            }
            if let Some(marker) = arg.marker {
                self.bool(true);
                self.hash_arg_marker(marker);
            } else {
                self.bool(false);
            }
        }
    }

    fn hash_policy_pattern(&mut self, pattern: &HirPolicyPattern) {
        match pattern {
            HirPolicyPattern::Member(sym) => {
                self.tag("pol_pat_member");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirPolicyPattern::Wildcard => self.tag("pol_pat_wild"),
            HirPolicyPattern::Or(alts) => {
                self.tag("pol_pat_or");
                self.usize(alts.len());
                for alt in alts {
                    self.hash_policy_pattern(alt);
                }
            }
        }
    }

    fn hash_json_value(&mut self, value: &JsonValue) {
        match value {
            JsonValue::Object(members) => {
                self.tag("json_obj");
                self.usize(members.len());
                for member in members {
                    self.str(self.analysis.interner.resolve(member.key));
                    self.hash_json_value(&member.value);
                }
            }
            JsonValue::Array(items) => {
                self.tag("json_arr");
                self.usize(items.len());
                for item in items {
                    self.hash_json_value(item);
                }
            }
            JsonValue::String(sym) => {
                self.tag("json_str");
                self.str(self.analysis.interner.resolve(*sym));
            }
            JsonValue::Int(v) => {
                self.tag("json_int");
                self.hasher.update(&v.to_be_bytes());
            }
            JsonValue::Float(v) => {
                self.tag("json_float");
                self.hasher.update(&v.to_bits().to_be_bytes());
            }
            JsonValue::Bool(v) => {
                self.tag("json_bool");
                self.bool(*v);
            }
            JsonValue::Null => self.tag("json_null"),
        }
    }

    fn hash_reduction_op(&mut self, op: HirReductionOp) {
        match op {
            HirReductionOp::Sum => self.tag("red_sum"),
            HirReductionOp::Product => self.tag("red_product"),
            HirReductionOp::Max => self.tag("red_max"),
            HirReductionOp::Min => self.tag("red_min"),
            HirReductionOp::ArgMax => self.tag("red_argmax"),
            HirReductionOp::ArgMin => self.tag("red_argmin"),
            HirReductionOp::All => self.tag("red_all"),
            HirReductionOp::Any => self.tag("red_any"),
            HirReductionOp::Count => self.tag("red_count"),
            HirReductionOp::First => self.tag("red_first"),
            HirReductionOp::Param(sym) => {
                self.tag("red_param");
                self.str(self.analysis.interner.resolve(sym));
            }
        }
    }

    fn hash_sort_direction(&mut self, dir: HirSortDirection) {
        match dir {
            HirSortDirection::Ascending => self.tag("sort_asc"),
            HirSortDirection::Descending => self.tag("sort_desc"),
            HirSortDirection::Param(sym) => {
                self.tag("sort_param");
                self.str(self.analysis.interner.resolve(sym));
            }
        }
    }

    fn hash_filum_mode(&mut self, filum: Option<HirFilum>) {
        match filum {
            Some(f) => {
                self.bool(true);
                match f.mode {
                    HirFilumMode::Lane => self.tag("filum_lane"),
                    HirFilumMode::Group => self.tag("filum_group"),
                }
            }
            None => self.bool(false),
        }
    }

    fn hash_filum_directive(&mut self, directive: HirFilumDirective) {
        match directive {
            HirFilumDirective::Lane => self.tag("dir_lane"),
            HirFilumDirective::Ordered => self.tag("dir_ordered"),
        }
    }

    fn hash_loop_guard_polarity(&mut self, polarity: Option<HirLoopGuardPolarity>) {
        match polarity {
            Some(HirLoopGuardPolarity::While) => self.tag("guard_while"),
            Some(HirLoopGuardPolarity::Until) => self.tag("guard_until"),
            None => self.tag("guard_none"),
        }
    }

    fn hash_range_kind(&mut self, kind: HirRangeKind) {
        match kind {
            HirRangeKind::Exclusive => self.tag("range_exclusive"),
            HirRangeKind::Inclusive => self.tag("range_inclusive"),
        }
    }

    fn hash_range_step_fact(&mut self, fact: HirRangeStepFact) {
        match fact {
            HirRangeStepFact::Absent => self.tag("step_absent"),
            HirRangeStepFact::KnownPositive => self.tag("step_pos"),
            HirRangeStepFact::KnownNonpositive => self.tag("step_nonpos"),
            HirRangeStepFact::Unknown => self.tag("step_unknown"),
        }
    }

    fn hash_conversion_target(&mut self, target: &HirConversionTarget) {
        match target {
            HirConversionTarget::Type(ty) => {
                self.tag("conv_target_type");
                self.ty(*ty);
            }
        }
    }

    fn hash_conversion_route(&mut self, route: Option<&HirConversionRoute>) {
        match route {
            Some(HirConversionRoute::Enum { row, members }) => {
                self.tag("conv_route_enum");
                match row {
                    HirEnumConversionRow::ToInt => self.tag("row_to_int"),
                    HirEnumConversionRow::FromInt => self.tag("row_from_int"),
                    HirEnumConversionRow::ToString => self.tag("row_to_string"),
                }
                self.usize(members.len());
                for member in members {
                    self.str(self.analysis.interner.resolve(member.name));
                    match member.value {
                        Some(v) => {
                            self.bool(true);
                            self.hasher.update(&v.to_be_bytes());
                        }
                        None => self.bool(false),
                    }
                }
            }
            Some(HirConversionRoute::Function { def_id, failable }) => {
                self.tag("conv_route_fn");
                self.ref_def(*def_id);
                self.bool(*failable);
            }
            None => self.tag("conv_route_none"),
        }
    }

    fn hash_store_site(&mut self, site: Option<&HirStoreSite>) {
        match site {
            Some(site) => {
                self.tag("conv_implicit_some");
                let kind_tag = match site.kind {
                    HirStoreKind::Declaration => "decl",
                    HirStoreKind::Assignment => "assign",
                    HirStoreKind::Argument => "arg",
                    HirStoreKind::ParameterDefault => "param_default",
                    HirStoreKind::Return => "return",
                    HirStoreKind::Yield => "yield",
                    HirStoreKind::Throw => "throw",
                    HirStoreKind::Field => "field",
                    HirStoreKind::Element => "elem",
                    HirStoreKind::TuplePosition => "tuple_pos",
                    HirStoreKind::ConversionDefault => "conv_default",
                    HirStoreKind::AwaitBinding => "await_binding",
                };
                self.str(kind_tag);
                if let Some(slot) = site.slot {
                    self.bool(true);
                    self.str(self.analysis.interner.resolve(slot));
                } else {
                    self.bool(false);
                }
            }
            None => self.tag("conv_implicit_none"),
        }
    }

    fn hash_scan_group_domain(&mut self, domain: Option<&HirScanGroupDomain>) {
        match domain {
            Some(domain) => {
                self.bool(true);
                self.usize(domain.key_domains.len());
                for key_domain in &domain.key_domains {
                    match key_domain {
                        HirScanKeyDomain::IntegerRange { min, max } => {
                            self.tag("scan_dom_range");
                            self.hasher.update(&min.to_be_bytes());
                            self.hasher.update(&max.to_be_bytes());
                        }
                        HirScanKeyDomain::IntegerWidth(width) => {
                            self.tag("scan_dom_width");
                            self.str(&format!("{width:?}"));
                        }
                    }
                }
            }
            None => self.bool(false),
        }
    }

    fn hash_literal(&mut self, lit: &HirLiteral) {
        match lit {
            HirLiteral::Int(v) => {
                self.tag("lit_int");
                self.hasher.update(&v.to_be_bytes());
            }
            HirLiteral::IntText { value, text } => {
                self.tag("lit_int_text");
                self.hasher.update(&value.to_be_bytes());
                self.str(self.analysis.interner.resolve(*text));
            }
            HirLiteral::BigInt(text) => {
                self.tag("lit_bigint");
                self.str(text);
            }
            HirLiteral::Infinity => self.tag("lit_inf"),
            HirLiteral::NaN => self.tag("lit_nan"),
            HirLiteral::Float(v) => {
                self.tag("lit_float");
                self.hasher.update(&v.to_bits().to_be_bytes());
            }
            HirLiteral::FloatText { value, text, atom } => {
                self.tag("lit_float_text");
                self.hasher.update(&value.to_bits().to_be_bytes());
                self.str(self.analysis.interner.resolve(*text));
                match atom {
                    Some(a) => {
                        self.bool(true);
                        self.str(&a.glyph().to_string());
                    }
                    None => self.bool(false),
                }
            }
            HirLiteral::String(sym) => {
                self.tag("lit_str");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirLiteral::Ascii(sym) => {
                self.tag("lit_ascii");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirLiteral::Bytes(sym) => {
                self.tag("lit_bytes");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirLiteral::JsonValue(val) => {
                self.tag("lit_json");
                self.hash_json_value(val);
            }
            HirLiteral::Regex(pattern, flags) => {
                self.tag("lit_regex");
                self.str(self.analysis.interner.resolve(*pattern));
                match flags {
                    Some(f) => {
                        self.bool(true);
                        self.str(self.analysis.interner.resolve(*f));
                    }
                    None => self.bool(false),
                }
            }
            HirLiteral::Bool(v) => {
                self.tag("lit_bool");
                self.bool(*v);
            }
            HirLiteral::Nil => self.tag("lit_nil"),
        }
    }

    fn hash_bin_op(&mut self, op: HirBinOp) {
        self.tag("bin_op");
        self.str(&format!("{op:?}"));
    }

    fn hash_un_op(&mut self, op: HirUnOp) {
        self.tag("un_op");
        self.str(&format!("{op:?}"));
    }
}

impl HirVisitor for BodyHashCtx<'_> {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.bind_def(def_id, name);
    }

    fn visit_pattern(&mut self, pattern: &HirPattern) {
        match pattern {
            HirPattern::Wildcard => self.tag("pat_wild"),
            HirPattern::Binding(def_id, name) => {
                self.tag("pat_bind");
                self.bind_def(*def_id, *name);
            }
            HirPattern::Alias(def_id, name, inner) => {
                self.tag("pat_alias");
                self.bind_def(*def_id, *name);
                self.visit_pattern(inner);
            }
            HirPattern::Variant(def_id, subpatterns) => {
                self.tag("pat_variant");
                self.ref_def(*def_id);
                self.usize(subpatterns.len());
                for sub in subpatterns {
                    self.visit_pattern(sub);
                }
            }
            HirPattern::TypeTest {
                ty,
                candidate,
                binding,
            } => {
                self.tag("pat_type_test");
                self.ty(*ty);
                match candidate {
                    Some(def_id) => {
                        self.bool(true);
                        self.ref_def(*def_id);
                    }
                    None => self.bool(false),
                }
                match binding {
                    Some((def_id, name)) => {
                        self.bool(true);
                        self.bind_def(*def_id, *name);
                    }
                    None => self.bool(false),
                }
            }
            HirPattern::Family {
                family,
                binding,
                resolved,
            } => {
                self.tag("pat_family");
                let family_tag = match family {
                    HirPatternFamily::Record => "record",
                    HirPatternFamily::Tensor => "tensor",
                };
                self.str(family_tag);
                match binding {
                    Some((def_id, name)) => {
                        self.bool(true);
                        self.bind_def(*def_id, *name);
                    }
                    None => self.bool(false),
                }
                self.opt_type(*resolved);
            }
            HirPattern::Or(alternatives) => {
                self.tag("pat_or");
                self.usize(alternatives.len());
                for alt in alternatives {
                    self.visit_pattern(alt);
                }
            }
            HirPattern::Literal(lit) => {
                self.tag("pat_lit");
                self.hash_literal(lit);
            }
            HirPattern::NegatedLiteral(lit) => {
                self.tag("pat_neg_lit");
                self.hash_literal(lit);
            }
        }
    }

    fn visit_object_field(&mut self, field: &HirObjectField) {
        self.tag("obj_field");
        match &field.key {
            HirObjectKey::Ident(sym) => {
                self.tag("obj_key_ident");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirObjectKey::String(sym) => {
                self.tag("obj_key_str");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirObjectKey::Computed(expr) => {
                self.tag("obj_key_computed");
                self.visit_expr(expr);
            }
            HirObjectKey::Spread(expr) => {
                self.tag("obj_key_spread");
                self.visit_expr(expr);
            }
        }
        match &field.value {
            Some(value) => {
                self.bool(true);
                self.visit_expr(value);
            }
            None => self.bool(false),
        }
    }

    fn visit_param(&mut self, param: &HirParam) {
        self.tag("param");
        self.bind_def(param.def_id, param.name);
        self.ty(param.ty);
        self.str(&format!("{:?}", param.mode));
        self.bools(&[param.optional, param.sponte]);
        match &param.default {
            Some(default) => {
                self.bool(true);
                self.visit_expr(default);
            }
            None => self.bool(false),
        }
    }

    fn visit_field(&mut self, field: &HirField) {
        self.tag("field");
        self.str(self.analysis.interner.resolve(field.name));
        self.ty(field.ty);
        self.str(&format!("{:?}", field.modifier));
        self.bool(field.sponte);
        match &field.init {
            Some(init) => {
                self.bool(true);
                self.visit_expr(init);
            }
            None => self.bool(false),
        }
    }

    fn visit_method(&mut self, method: &radix_module::hir::HirMethod) {
        self.tag("method");
        self.str(self.analysis.interner.resolve(method.func.name));
        walk_method(self, method);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.tag("local");
        self.bind_def(local.def_id, local.name);
        self.bool(local.mutable);
        self.opt_type(local.ty);
        if let Some(init) = &local.init {
            self.bool(true);
            self.visit_expr(init);
        } else {
            self.bool(false);
        }
    }

    fn visit_block(&mut self, block: &HirBlock) {
        self.tag("block_enter");
        walk_block(self, block);
        self.tag("block_exit");
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        let stmt_tag = match &stmt.kind {
            HirStatementKind::Local(_) => "local",
            HirStatementKind::Expr(_) => "expr",
            HirStatementKind::Return(v) => {
                if v.is_some() {
                    "return_val"
                } else {
                    "return_void"
                }
            }
            HirStatementKind::ReturnThread(v) => {
                if v.is_some() {
                    "return_thread_val"
                } else {
                    "return_thread_void"
                }
            }
            HirStatementKind::ReduceNext(_) => "reduce_next",
            HirStatementKind::ReduceStop => "reduce_stop",
            HirStatementKind::UnsupportedReduceStop => "unsupported_reduce_stop",
            HirStatementKind::Break(None) => "break",
            HirStatementKind::Break(Some(_)) => "break_targeted",
            HirStatementKind::Continue(None) => "continue",
            HirStatementKind::Continue(Some(_)) => "continue_targeted",
            HirStatementKind::Pass => "pass",
            HirStatementKind::IncDec(inc_dec) => match inc_dec.op {
                radix_module::hir::HirIncDecOp::Inc => "inc",
                radix_module::hir::HirIncDecOp::Dec => "dec",
            },
            HirStatementKind::Guard(_) => "guard",
        };
        self.tag("stmt_enter");
        self.str(stmt_tag);
        if let HirStatementKind::Break(Some(target)) | HirStatementKind::Continue(Some(target)) =
            &stmt.kind
        {
            self.usize(target.coordinates.len());
            for (def_id, sym) in &target.coordinates {
                self.ref_def(*def_id);
                self.str(self.analysis.interner.resolve(*sym));
            }
            match target.target_id {
                None => self.tag("target_none"),
                Some(radix_module::hir::ControlTargetId::Sequential(id, level)) => {
                    self.tag("target_seq");
                    self.usize(id.0 as usize);
                    self.usize(level);
                }
                Some(radix_module::hir::ControlTargetId::Lane(id)) => {
                    self.tag("target_lane");
                    self.usize(id.0 as usize);
                }
                Some(radix_module::hir::ControlTargetId::Breakable(id)) => {
                    self.tag("target_breakable");
                    self.usize(id.0 as usize);
                }
            }
        }
        walk_stmt(self, stmt);
        self.tag("stmt_exit");
    }

    #[allow(clippy::too_many_lines)] // WHY: exhaustive canonical hash over every HirExpressionKind payload field.
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.tag("expr_enter");
        self.opt_type(expr.ty);
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.str("path");
                self.ref_def(*def_id);
            }
            HirExpressionKind::Literal(lit) => {
                self.str("literal");
                self.hash_literal(lit);
            }
            HirExpressionKind::Binary(op, _, _) => {
                self.str("binary");
                self.hash_bin_op(*op);
            }
            HirExpressionKind::Unary(op, _) => {
                self.str("unary");
                self.hash_un_op(*op);
            }
            HirExpressionKind::Call(_, type_args, args, error_arm) => {
                self.str("call");
                self.usize(type_args.len());
                for ty in type_args {
                    self.ty(*ty);
                }
                self.hash_call_args_meta(args);
                if let Some(arm) = error_arm {
                    self.bool(true);
                    self.ref_def(*arm);
                } else {
                    self.bool(false);
                }
            }
            HirExpressionKind::MethodCall(_, sym, type_args, args, error_arm) => {
                self.str("method_call");
                self.str(self.analysis.interner.resolve(*sym));
                self.usize(type_args.len());
                for ty in type_args {
                    self.ty(*ty);
                }
                self.hash_call_args_meta(args);
                if let Some(arm) = error_arm {
                    self.bool(true);
                    self.ref_def(*arm);
                } else {
                    self.bool(false);
                }
            }
            HirExpressionKind::Field(_, sym) => {
                self.str("field");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirExpressionKind::Struct(def_id, fields) => {
                self.str("struct");
                self.ref_def(*def_id);
                self.usize(fields.len());
                for (name, _) in fields {
                    self.str(self.analysis.interner.resolve(*name));
                }
            }
            HirExpressionKind::FormatCall(sym, _) => {
                self.str("format_call");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirExpressionKind::Embed(sym) => {
                self.str("embed");
                self.str(self.analysis.interner.resolve(*sym));
            }
            HirExpressionKind::Range {
                step,
                implied_start,
                descending,
                kind,
                step_fact,
                ..
            } => {
                self.str("range");
                self.bool(step.is_some());
                self.bools(&[*implied_start, *descending]);
                self.hash_range_kind(*kind);
                self.hash_range_step_fact(*step_fact);
            }
            HirExpressionKind::Reduction {
                op,
                lockstep,
                group,
                filter,
                body,
                identity,
                mutable,
                filum,
                ..
            } => {
                self.str("reduction");
                self.hash_reduction_op(*op);
                self.usize(lockstep.len());
                self.bools(&[
                    group.is_some(),
                    filter.is_some(),
                    body.is_some(),
                    identity.is_some(),
                    *mutable,
                ]);
                match filum {
                    Some(d) => {
                        self.bool(true);
                        self.hash_filum_directive(*d);
                    }
                    None => self.bool(false),
                }
            }
            HirExpressionKind::Sort {
                direction,
                source_mode,
                body,
                mutable,
                ..
            } => {
                self.str("sort");
                self.hash_sort_direction(*direction);
                let mode_tag = match source_mode {
                    HirSortSource::Values => "values",
                    HirSortSource::Keys => "keys",
                };
                self.str(mode_tag);
                self.bools(&[body.is_some(), *mutable]);
            }
            HirExpressionKind::SortKeys {
                source_mode,
                keys,
                range,
                ..
            } => {
                self.str("sort_keys");
                let mode_tag = match source_mode {
                    HirSortSource::Values => "values",
                    HirSortSource::Keys => "keys",
                };
                self.str(mode_tag);
                self.usize(keys.len());
                for key in keys {
                    self.str(self.analysis.interner.resolve(key.name));
                    self.str(key.direction.glyph());
                }
                match range {
                    Some(range) => {
                        self.bool(true);
                        self.str(&format!("{:?}", range.mode));
                    }
                    None => self.bool(false),
                }
            }
            HirExpressionKind::Ref(kind, _) => {
                self.str("ref");
                self.str(&format!("{kind:?}"));
            }
            HirExpressionKind::Conversion {
                target,
                params,
                recovery,
                route,
                implicit,
                ..
            } => {
                self.str("conversion");
                self.hash_conversion_target(target);
                self.usize(params.len());
                for param in params {
                    self.str(self.analysis.interner.resolve(*param));
                }
                self.bool(recovery.is_some());
                self.hash_conversion_route(route.as_ref());
                self.hash_store_site(implicit.as_ref());
            }
            HirExpressionKind::Widen { from, to, .. } => {
                self.str("widen");
                self.ty(*from);
                self.ty(*to);
            }
            HirExpressionKind::Ascribe {
                target, entries, ..
            } => {
                self.str("ascribe");
                self.ty(*target);
                match entries {
                    Some(fields) => {
                        self.bool(true);
                        self.usize(fields.len());
                    }
                    None => self.bool(false),
                }
            }
            HirExpressionKind::Empty => self.str("empty"),
            HirExpressionKind::Index(_, _) => self.str("index"),
            HirExpressionKind::OptionalChain(_, kind) => {
                self.str("optional_chain");
                match kind {
                    HirOptionalChainKind::Member(sym) => {
                        self.tag("opt_member");
                        self.str(self.analysis.interner.resolve(*sym));
                    }
                    HirOptionalChainKind::Index(_) => self.tag("opt_index"),
                    HirOptionalChainKind::Call(args) => {
                        self.tag("opt_call");
                        self.hash_call_args_meta(args);
                    }
                }
            }
            HirExpressionKind::NonNull(_, kind) => {
                self.str("non_null");
                match kind {
                    HirNonNullKind::Value => self.tag("non_null_value"),
                    HirNonNullKind::Member(sym) => {
                        self.tag("non_null_member");
                        self.str(self.analysis.interner.resolve(*sym));
                    }
                    HirNonNullKind::Index(_) => self.tag("non_null_index"),
                    HirNonNullKind::Call(args) => {
                        self.tag("non_null_call");
                        self.hash_call_args_meta(args);
                    }
                }
            }
            HirExpressionKind::Block(_) => self.str("block"),
            HirExpressionKind::If {
                then_catch,
                else_block,
                ..
            } => {
                self.str("if");
                match then_catch {
                    Some(catch) => {
                        self.bool(true);
                        self.opt_type(catch.binding_ty);
                    }
                    None => self.bool(false),
                }
                self.bool(else_block.is_some());
            }
            HirExpressionKind::Match {
                scrutinees,
                arms,
                exhaustive,
            } => {
                self.str("match");
                self.bool(*exhaustive);
                self.usize(scrutinees.len());
                self.usize(arms.len());
            }
            HirExpressionKind::PolicyDispatch {
                param,
                param_span: _,
                arms,
                exhaustive,
            } => {
                self.str("policy_dispatch");
                self.str(self.analysis.interner.resolve(*param));
                self.bool(*exhaustive);
                self.usize(arms.len());
                for arm in arms {
                    self.hash_policy_pattern(&arm.pattern);
                    self.bool(arm.is_default);
                }
            }
            HirExpressionKind::PolicyTest {
                param,
                member,
                negated,
                member_span: _,
            } => {
                self.str("policy_test");
                self.str(self.analysis.interner.resolve(*param));
                self.str(self.analysis.interner.resolve(*member));
                self.bool(*negated);
            }
            HirExpressionKind::For {
                mode,
                filum,
                binding_ty,
                guard,
                filter,
                mutable,
                ..
            } => {
                self.str("for");
                let mode_tag = match mode {
                    HirForMode::From => "from",
                    HirForMode::Ref => "ref",
                    HirForMode::Range => "range",
                };
                self.str(mode_tag);
                self.hash_filum_mode(*filum);
                self.opt_type(*binding_ty);
                self.hash_loop_guard_polarity(guard.as_ref().map(|g| g.polarity));
                self.bools(&[filter.is_some(), *mutable]);
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                mutable,
                thread,
                ..
            } => {
                self.str("for_lockstep");
                self.usize(sources.len());
                self.hash_loop_guard_polarity(guard.as_ref().map(|g| g.polarity));
                self.bools(&[filter.is_some(), *mutable]);
                self.hash_filum_mode(*thread);
            }
            HirExpressionKind::ForFields {
                guard,
                filter,
                steps,
                ..
            } => {
                self.str("for_fields");
                self.hash_loop_guard_polarity(guard.as_ref().map(|g| g.polarity));
                self.bool(filter.is_some());
                self.usize(steps.len());
                for step in steps {
                    self.str(self.analysis.interner.resolve(step.name));
                }
            }
            HirExpressionKind::MapFields {
                additional,
                name_binding,
                coordinates,
                space_map,
                conversion,
                steps,
                ..
            } => {
                self.str("map_fields");
                self.usize(additional.len());
                self.bool(name_binding.is_some());
                self.usize(coordinates.len());
                self.bool(*space_map);
                self.opt_type(*conversion);
                self.usize(steps.len());
                for step in steps {
                    self.str(self.analysis.interner.resolve(step.name));
                }
            }
            HirExpressionKind::ForRange {
                ranges, mutable, ..
            } => {
                self.str("for_range");
                self.usize(ranges.len());
                self.bool(*mutable);
            }
            HirExpressionKind::Assign(_, _) => self.str("assign"),
            HirExpressionKind::Marked { marker, .. } => {
                self.str("marked");
                self.hash_arg_marker(*marker);
            }
            HirExpressionKind::ConversionAssign {
                recovery, params, ..
            } => {
                self.str("conversion_assign");
                self.bool(recovery.is_some());
                self.usize(params.len());
                for param in params {
                    self.str(self.analysis.interner.resolve(*param));
                }
            }
            HirExpressionKind::Array(elements) => {
                self.str("array");
                self.usize(elements.len());
                for elem in elements {
                    match elem {
                        HirArrayElement::Expr(_) => self.tag("arr_expr"),
                        HirArrayElement::Spread(_) => self.tag("arr_spread"),
                        HirArrayElement::Infer(_) => self.tag("arr_infer"),
                    }
                }
            }
            HirExpressionKind::Tuple(_, explicit_tys) => {
                self.str("tuple");
                match explicit_tys {
                    Some(tys) => {
                        self.bool(true);
                        self.usize(tys.len());
                        for ty in tys {
                            self.ty(*ty);
                        }
                    }
                    None => self.bool(false),
                }
            }
            HirExpressionKind::ReadLine => self.str("read_line"),
            HirExpressionKind::Comptime(_) => self.str("comptime"),
            HirExpressionKind::Assert(_, message) => {
                self.str("assert");
                self.bool(message.is_some());
            }
            HirExpressionKind::Panic(_) => self.str("panic"),
            HirExpressionKind::Throw(_) => self.str("throw"),
            HirExpressionKind::Handled { catch, .. } => {
                self.str("handled");
                self.opt_type(catch.binding_ty);
            }
            HirExpressionKind::Trap(_) => self.str("trap"),
            HirExpressionKind::CallDefault { err_ty, .. } => {
                self.str("call_default");
                self.opt_type(*err_ty);
            }
            HirExpressionKind::Closure(_, ret_ty, err_ty, _) => {
                self.str("closure");
                self.opt_type(*ret_ty);
                self.opt_type(*err_ty);
            }
            HirExpressionKind::LegacySuspend(_) => self.str("legacy_suspend"),
            HirExpressionKind::ReturnAwait(_) => self.str("return_await"),
            HirExpressionKind::Await(_) => self.str("await"),
            HirExpressionKind::Yield(_) => self.str("yield"),
            HirExpressionKind::Gradient {
                selected_arguments, ..
            } => {
                self.str("gradient");
                self.usize(selected_arguments.len());
            }
            HirExpressionKind::TypeCheck { positive, ty, .. } => {
                self.str("type_check");
                self.bool(*positive);
                self.ty(*ty);
            }
            HirExpressionKind::CopyInto { .. } => self.str("copy_into"),
            HirExpressionKind::SinkInto { .. } => self.str("sink_into"),
            HirExpressionKind::Format { spec, .. } => {
                self.str("format");
                self.str(self.analysis.interner.resolve(*spec));
            }
            HirExpressionKind::Error => {
                self.str("error");
                self.record_error("error expression in template body".to_owned());
            }
            HirExpressionKind::CarriedReduction { .. } => self.str("carried_reduction"),
            HirExpressionKind::CarriedReduce {
                state_ty, levels, ..
            } => {
                self.str("carried_reduce");
                self.opt_type(*state_ty);
                self.usize(*levels);
            }
            HirExpressionKind::Scan {
                op,
                total,
                group,
                group_domain,
                order,
                directive,
                ..
            } => {
                self.str("scan");
                self.hash_reduction_op(*op);
                let total_tag = match total {
                    HirScanTotal::Inclusive => "inclusive",
                    HirScanTotal::Exclusive => "exclusive",
                };
                self.str(total_tag);
                self.bool(group.is_some());
                self.hash_scan_group_domain(group_domain.as_ref());
                self.hash_sort_direction(*order);
                self.hash_filum_directive(*directive);
            }
            HirExpressionKind::ShapedCompare(cmp) => {
                self.str("shaped_compare");
                let op_tag = match cmp.op {
                    ShapedCompareOp::Below => "below",
                    ShapedCompareOp::BelowEq => "beloweq",
                    ShapedCompareOp::Above => "above",
                    ShapedCompareOp::AboveEq => "aboveeq",
                };
                let family_tag = match cmp.ty.family {
                    ShapedFamily::Tensor => "tensor",
                    ShapedFamily::Vector => "vector",
                    ShapedFamily::Matrix => "matrix",
                };
                let broadcast_tag = match cmp.operands.broadcast() {
                    ShapedCompareBroadcast::Shapes => "shapes",
                    ShapedCompareBroadcast::ShapeScalar => "shape_scalar",
                    ShapedCompareBroadcast::ScalarShape => "scalar_shape",
                };
                self.str(op_tag);
                self.str(family_tag);
                self.ty(cmp.ty.element);
                self.index(cmp.ty.shape);
                self.str(broadcast_tag);
            }
            HirExpressionKind::ShapedConversion(conv) => {
                self.str("shaped_conversion");
                self.ty(conv.target_element);
                self.usize(conv.params.len());
                for param in &conv.params {
                    self.str(self.analysis.interner.resolve(*param));
                }
                self.bool(conv.recovery.is_some());
            }
            HirExpressionKind::Route { route, opener } => {
                self.str("route");
                self.str(self.analysis.interner.resolve(*route));
                self.bool(opener.is_some());
            }
            HirExpressionKind::Deref(_) => self.str("deref"),
            HirExpressionKind::ShapedConversionAssign(assign) => {
                self.str("shaped_conversion_assign");
                self.usize(assign.params.len());
                for param in &assign.params {
                    self.str(self.analysis.interner.resolve(*param));
                }
                self.bool(assign.recovery.is_some());
            }
            HirExpressionKind::PointConstruct { target, fields, .. } => {
                self.str("point_construct");
                self.ty(*target);
                self.usize(fields.len());
            }
            HirExpressionKind::SpaceSpecialize { .. } => {
                self.str("space_specialize");
            }
        }
        walk_expr(self, expr);
        self.tag("expr_exit");
    }
}

#[cfg(test)]
#[path = "template_deps_test.rs"]
mod template_deps_test;
