//! Provenance stamps, revision validation, and fail-closed wrappers for dependency facts.
//!
//! A [`DependencyFactTable`] alone does not prove which module, type arena,
//! provider revision, or analysis snapshot produced it. [`ValidatedDependencyFacts`]
//! pairs the table with a [`DependencyFactProvenance`] stamp and fails closed on
//! missing rows, default/empty tables, stale revisions, or irrecoverable reload gaps.

use super::collector::DependencyAnalysisInput;
use super::table::DependencyFactTable;
use super::types::{DependencyModuleKey, DependencyOwner};
use super::{analyze_dependency_facts, analyze_dependency_facts_with_presentation};
use crate::TypeTable;
use radix_hir::{HirModule, HirPresentation, LibraryRegistry};
use radix_lexer::Interner;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Well-known irrecoverable reload gap tags recorded in [`DependencyFactProvenance`].
pub const GAP_IMPORTED_AD_ROUTES: &str = "imported_ad_routes_unverified";
/// Authored pre-alias route spellings were unavailable during collection (`presentation == None`).
pub const GAP_MISSING_PRESENTATION: &str = "missing_presentation";
/// Package-level module/import identity metadata was unavailable.
pub const GAP_MISSING_PACKAGE_IDENTITIES: &str = "missing_package_import_identities";
/// Ordinary lexical symbol entries (`Local`, `Param`, `Function`) were dropped by snapshot reload.
pub const GAP_LOSSY_RESOLVER_SYMBOLS: &str = "lossy_resolver_symbols";
/// Provider/interface revision was absent or unproven.
pub const GAP_UNVERIFIED_PROVIDER_REVISION: &str = "unverified_provider_revision";
/// Evidence came from a carried `ProviderUnit` lacking `presentation`, `libraries`, and side tables.
pub const GAP_REDUCED_PROVIDER_UNIT: &str = "reduced_provider_unit";
/// Evidence was invalidated by an HIR rewrite/qualification/discard pass and not yet rebuilt.
pub const GAP_INVALIDATED_BY_MUTATION: &str = "invalidated_by_mutation";
/// Evidence came from a default/empty sentinel table rather than analysis.
pub const GAP_DEFAULT_OR_EMPTY: &str = "default_or_empty_table";

const MODULE_REV_DOMAIN: &[u8] = b"faber.dependency-facts.module-rev.v1\0";
const TYPE_ARENA_REV_DOMAIN: &[u8] = b"faber.dependency-facts.type-arena-rev.v1\0";
const PROVIDER_REV_DOMAIN: &[u8] = b"faber.dependency-facts.provider-rev.v1\0";

/// How the underlying arenas and resolver were obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DependencyEvidenceOrigin {
    /// Fresh same-process semantic analysis with live resolver metadata.
    Live,
    /// Reconstructed from a FHIR / compact S-exp / BFAB snapshot (`ResolverSnapshot` is lossy).
    ReloadedSnapshot,
    /// Constructed from raw loaded arenas or a reduced `ProviderUnit` without snapshot certification.
    UnverifiedLoaded,
    /// Default or missing placeholder evidence; never authorizes omission.
    DefaultOrEmpty,
}

/// Revision stamp binding a [`DependencyFactTable`] to its exact analysis inputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyFactProvenance {
    /// Canonical module identity of the analyzed unit.
    pub unit_module: DependencyModuleKey,
    /// Analysis run stamp (`0` is treated as unverified sentinel).
    pub analysis_stamp: u64,
    /// Deterministic digest over HIR, dependency-relevant library provenance, interner, and route texts.
    pub module_revision: String,
    /// Deterministic digest over the provider/interface closure revision.
    pub provider_revision: String,
    /// Deterministic digest over the resolved `TypeTable` snapshot.
    pub type_arena_revision: String,
    /// Origin of the analyzed module carrier.
    pub origin: DependencyEvidenceOrigin,
    /// Whether `HirPresentation` (carrying pre-alias `route-text` spellings) was attached.
    pub presentation_attached: bool,
    /// Explicit machine-readable gaps that prevent sound omission authorization.
    pub irrecoverable_gaps: BTreeSet<String>,
}

impl DependencyFactProvenance {
    /// Sentinel provenance for missing, default, or unverified tables.
    #[must_use]
    pub fn unverified_default(unit_module: DependencyModuleKey) -> Self {
        let mut irrecoverable_gaps = BTreeSet::new();
        irrecoverable_gaps.insert(GAP_DEFAULT_OR_EMPTY.to_owned());
        Self {
            unit_module,
            analysis_stamp: 0,
            module_revision: String::new(),
            provider_revision: String::new(),
            type_arena_revision: String::new(),
            origin: DependencyEvidenceOrigin::DefaultOrEmpty,
            presentation_attached: false,
            irrecoverable_gaps,
        }
    }

    /// Return `true` only when this stamp is complete, live, hash-bound, and gap-free.
    #[must_use]
    pub fn is_sound_for_omission(&self) -> bool {
        self.origin == DependencyEvidenceOrigin::Live
            && self.analysis_stamp != 0
            && !self.module_revision.is_empty()
            && !self.provider_revision.is_empty()
            && !self.type_arena_revision.is_empty()
            && self.presentation_attached
            && self.irrecoverable_gaps.is_empty()
    }

    /// Validate that `self` matches `expected` on every binding field.
    ///
    /// # Errors
    /// Returns the first mismatching provenance invariant as [`DependencyFactInvalidation`].
    pub fn validate_against(&self, expected: &Self) -> Result<(), DependencyFactInvalidation> {
        if self.origin == DependencyEvidenceOrigin::DefaultOrEmpty {
            return Err(DependencyFactInvalidation::DefaultOrEmptyEvidence);
        }
        if self.analysis_stamp == 0 {
            return Err(DependencyFactInvalidation::MissingProvenance(
                "analysis_stamp",
            ));
        }
        if self.module_revision.is_empty() {
            return Err(DependencyFactInvalidation::MissingProvenance(
                "module_revision",
            ));
        }
        if self.provider_revision.is_empty() {
            return Err(DependencyFactInvalidation::MissingProvenance(
                "provider_revision",
            ));
        }
        if self.type_arena_revision.is_empty() {
            return Err(DependencyFactInvalidation::MissingProvenance(
                "type_arena_revision",
            ));
        }
        if self.unit_module != expected.unit_module {
            return Err(DependencyFactInvalidation::ModuleMismatch {
                expected: expected.unit_module.clone(),
                found: self.unit_module.clone(),
            });
        }
        if self.analysis_stamp != expected.analysis_stamp {
            return Err(DependencyFactInvalidation::AnalysisStampMismatch {
                expected: expected.analysis_stamp,
                found: self.analysis_stamp,
            });
        }
        if self.module_revision != expected.module_revision {
            return Err(DependencyFactInvalidation::ModuleRevisionMismatch);
        }
        if self.provider_revision != expected.provider_revision {
            return Err(DependencyFactInvalidation::ProviderRevisionMismatch);
        }
        if self.type_arena_revision != expected.type_arena_revision {
            return Err(DependencyFactInvalidation::TypeArenaRevisionMismatch);
        }
        if self.origin != expected.origin {
            return Err(DependencyFactInvalidation::OriginMismatch {
                expected: expected.origin,
                found: self.origin,
            });
        }
        if self.presentation_attached != expected.presentation_attached {
            return Err(DependencyFactInvalidation::PresentationMismatch {
                expected: expected.presentation_attached,
                found: self.presentation_attached,
            });
        }
        if self.irrecoverable_gaps != expected.irrecoverable_gaps {
            return Err(DependencyFactInvalidation::GapMismatch);
        }
        Ok(())
    }

    /// Add one irrecoverable metadata gap tag.
    pub fn record_gap(&mut self, gap: impl Into<String>) {
        self.irrecoverable_gaps.insert(gap.into());
    }
}

/// Reason cached or reloaded dependency-fact evidence was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependencyFactInvalidation {
    /// Table came from a default/unverified sentinel rather than analysis.
    DefaultOrEmptyEvidence,
    /// A required provenance field was empty or zero.
    MissingProvenance(&'static str),
    /// Owning module identity changed.
    ModuleMismatch {
        /// Expected unit module identity.
        expected: DependencyModuleKey,
        /// Module identity stamped on the cached table.
        found: DependencyModuleKey,
    },
    /// Analysis stamp changed.
    AnalysisStampMismatch {
        /// Expected analysis stamp.
        expected: u64,
        /// Stamp recorded on the cached table.
        found: u64,
    },
    /// Module HIR, library provenance, interner, or presentation route texts changed.
    ModuleRevisionMismatch,
    /// Provider or imported-interface revision changed.
    ProviderRevisionMismatch,
    /// Type arena snapshot changed.
    TypeArenaRevisionMismatch,
    /// Evidence origin changed (e.g. live vs reloaded snapshot).
    OriginMismatch {
        /// Expected carrier origin.
        expected: DependencyEvidenceOrigin,
        /// Origin recorded on the cached table.
        found: DependencyEvidenceOrigin,
    },
    /// Presentation attachment changed.
    PresentationMismatch {
        /// Expected presentation availability.
        expected: bool,
        /// Recorded presentation availability.
        found: bool,
    },
    /// Set of recorded irrecoverable gaps changed.
    GapMismatch,
}

/// Provenance-bound wrapper around [`DependencyFactTable`].
///
/// Consumers querying omission safety MUST pass the current expected
/// [`DependencyFactProvenance`] to [`Self::can_authorize_omission`]; stale,
/// default, missing, or gap-bearing evidence always returns `false`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedDependencyFacts {
    /// Revision stamp of the inputs used to compute [`Self::table`].
    pub provenance: DependencyFactProvenance,
    /// Deterministic owner-indexed direct dependency table.
    pub table: DependencyFactTable,
}

impl ValidatedDependencyFacts {
    /// Analyze directly from `input` (and optional `presentation`) and stamp with `provenance`.
    #[must_use]
    pub fn analyze(
        input: &DependencyAnalysisInput<'_>,
        presentation: Option<&HirPresentation>,
        provenance: DependencyFactProvenance,
    ) -> Self {
        let table = match presentation {
            Some(pres) => analyze_dependency_facts_with_presentation(input, pres),
            None => analyze_dependency_facts(input),
        };
        Self { provenance, table }
    }

    /// Pair an already-computed table with its provenance stamp.
    #[must_use]
    pub fn from_table(table: DependencyFactTable, provenance: DependencyFactProvenance) -> Self {
        Self { provenance, table }
    }

    /// Construct a default, unverified empty wrapper that can never authorize omission.
    #[must_use]
    pub fn empty_unverified(unit_module: DependencyModuleKey) -> Self {
        Self {
            provenance: DependencyFactProvenance::unverified_default(unit_module.clone()),
            table: DependencyFactTable::new(unit_module),
        }
    }

    /// Validate cached evidence against the caller's live `expected` provenance.
    ///
    /// # Errors
    /// Returns [`DependencyFactInvalidation`] on any mismatch or missing field.
    pub fn validate_against(
        &self,
        expected: &DependencyFactProvenance,
    ) -> Result<(), DependencyFactInvalidation> {
        self.provenance.validate_against(expected)?;
        if self.table.unit_module != expected.unit_module {
            return Err(DependencyFactInvalidation::ModuleMismatch {
                expected: expected.unit_module.clone(),
                found: self.table.unit_module.clone(),
            });
        }
        Ok(())
    }

    /// Fail-closed omission authorization check.
    ///
    /// Returns `true` ONLY when:
    /// 1. `self` validates cleanly against `expected`,
    /// 2. `self.provenance` is sound for omission (live, hash-bound, zero gaps), AND
    /// 3. `owner` has a present, `Complete`, empty row in `self.table`.
    #[must_use]
    pub fn can_authorize_omission(
        &self,
        owner: &DependencyOwner,
        expected: &DependencyFactProvenance,
    ) -> bool {
        self.validate_against(expected).is_ok()
            && self.provenance.is_sound_for_omission()
            && expected.is_sound_for_omission()
            && self.table.is_verified_empty(owner)
    }

    /// Return `true` only when `self` validates cleanly against `expected` and
    /// `owner` has a present row marked [`super::types::EvidenceStatus::Complete`].
    #[must_use]
    pub fn is_complete_for_owner(
        &self,
        owner: &DependencyOwner,
        expected: &DependencyFactProvenance,
    ) -> bool {
        self.validate_against(expected).is_ok() && self.table.is_complete(owner)
    }
}

struct Sha256Flavor(handroll::Sha256);

impl Sha256Flavor {
    fn new(domain: &[u8]) -> Self {
        let mut hasher = handroll::Sha256::new();
        hasher.update(domain);
        Self(hasher)
    }
}

impl postcard::ser_flavors::Flavor for Sha256Flavor {
    type Output = String;

    #[inline]
    fn try_extend(&mut self, data: &[u8]) -> postcard::Result<()> {
        self.0.update(data);
        Ok(())
    }

    #[inline]
    fn try_push(&mut self, data: u8) -> postcard::Result<()> {
        self.0.update(&[data]);
        Ok(())
    }

    fn finalize(self) -> postcard::Result<Self::Output> {
        Ok(self.0.finalize_hex())
    }
}

/// Compute a deterministic digest over HIR, dependency-relevant library provenance,
/// interner strings, and authored route-text payloads in `presentation`.
///
/// Omits retired Rust-runtime library slots so live and canonical-format-1 reloads
/// agree on the dependency-relevant library inputs. Returns an empty string on
/// serialization failure so callers fail closed.
#[must_use]
pub fn compute_module_revision(
    hir: &HirModule,
    libraries: &LibraryRegistry,
    interner: &Interner,
    presentation: Option<&HirPresentation>,
) -> String {
    let mut hasher = handroll::Sha256::new();
    hasher.update(MODULE_REV_DOMAIN);

    let Ok(hir_hex) = postcard::serialize_with_flavor(hir, Sha256Flavor::new(MODULE_REV_DOMAIN))
    else {
        return String::new();
    };
    hash_len_prefixed(&mut hasher, hir_hex.as_bytes());

    // Hash only dependency-relevant LibraryRegistry fields (sorted for determinism).
    let mut bindings: Vec<_> = libraries.bindings.iter().collect();
    bindings.sort_by_key(|(def_id, _)| def_id.0);
    hasher.update(&(bindings.len() as u64).to_be_bytes());
    for (def_id, binding) in bindings {
        hasher.update(&def_id.0.to_be_bytes());
        let Ok(hex) = postcard::serialize_with_flavor(
            &binding.identity,
            Sha256Flavor::new(MODULE_REV_DOMAIN),
        ) else {
            return String::new();
        };
        hash_len_prefixed(&mut hasher, hex.as_bytes());
    }

    let mut items: Vec<_> = libraries.items.iter().collect();
    items.sort_by_key(|(def_id, _)| def_id.0);
    hasher.update(&(items.len() as u64).to_be_bytes());
    for (def_id, item) in items {
        hasher.update(&def_id.0.to_be_bytes());
        hash_len_prefixed(&mut hasher, item.exported_name.as_bytes());
        hasher.update(&[u8::from(item.is_failable), u8::from(item.is_async)]);
        let Ok(hex) = postcard::serialize_with_flavor(
            &(&item.identity, &item.kind),
            Sha256Flavor::new(MODULE_REV_DOMAIN),
        ) else {
            return String::new();
        };
        hash_len_prefixed(&mut hasher, hex.as_bytes());
    }

    let mut reexports: Vec<_> = libraries.reexports.iter().collect();
    reexports.sort_by_key(|((ns, member), target)| (ns.0, member.as_str(), target.as_str()));
    hasher.update(&(reexports.len() as u64).to_be_bytes());
    for ((ns, member), target) in reexports {
        hasher.update(&ns.0.to_be_bytes());
        hash_len_prefixed(&mut hasher, member.as_bytes());
        hash_len_prefixed(&mut hasher, target.as_bytes());
    }

    // Hash interner string table length and ordered strings.
    let strings = interner.strings();
    hasher.update(&(strings.len() as u64).to_be_bytes());
    for s in strings {
        hash_len_prefixed(&mut hasher, s.as_bytes());
    }

    // Hash authored route-text aliases from presentation (ignoring unrelated trivia).
    match presentation {
        Some(pres) => {
            hasher.update(&[1]);
            let mut routes: Vec<_> = pres
                .exprs
                .route_texts()
                .map(|r| {
                    (
                        r.expr.0,
                        r.text.0,
                        strings.get(r.text.0 as usize).map(String::as_str),
                    )
                })
                .collect();
            routes.sort_unstable();
            hasher.update(&(routes.len() as u64).to_be_bytes());
            for (expr_id, sym_id, text) in routes {
                hasher.update(&expr_id.to_be_bytes());
                hasher.update(&sym_id.to_be_bytes());
                match text {
                    Some(s) => {
                        hasher.update(&[1]);
                        hash_len_prefixed(&mut hasher, s.as_bytes());
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
            }
        }
        None => {
            hasher.update(&[0]);
        }
    }

    hasher.finalize_hex()
}

/// Compute a deterministic digest over the resolved `TypeTable` snapshot.
///
/// Uses [`TypeTable::snapshot_with_resolved_policies`] so live pre-serialization
/// arenas and FHIR-reloaded arenas produce identical revisions. Returns an empty
/// string on serialization failure so callers fail closed.
#[must_use]
pub fn compute_type_arena_revision(types: &TypeTable) -> String {
    let snapshot = types.snapshot_with_resolved_policies();
    postcard::serialize_with_flavor(&snapshot, Sha256Flavor::new(TYPE_ARENA_REV_DOMAIN))
        .unwrap_or_default()
}

/// Compute a deterministic digest over sorted `(key, revision)` provider entries.
#[must_use]
pub fn hash_provider_revisions(entries: &[(String, String)]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort();
    let mut hasher = handroll::Sha256::new();
    hasher.update(PROVIDER_REV_DOMAIN);
    hasher.update(&(sorted.len() as u64).to_be_bytes());
    for (key, rev) in sorted {
        hash_len_prefixed(&mut hasher, key.as_bytes());
        hash_len_prefixed(&mut hasher, rev.as_bytes());
    }
    hasher.finalize_hex()
}

fn hash_len_prefixed(hasher: &mut handroll::Sha256, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}
