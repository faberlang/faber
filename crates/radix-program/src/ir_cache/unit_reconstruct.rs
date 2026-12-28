//! Transactional reconstruction of a cached package unit with current provider handles (`#343`).
//!
//! Turns a validated D2 [`LoadedPackageRecord`] module snapshot and F4 [`ImportedReferenceTable`]
//! into an owned [`AnalyzedModule`] usable by body consumers:
//!
//! 1. Verifies the admission record digest, structure, completeness, policy digest, derivation
//!    digest, target, route, and module payload digest (failing closed as
//!    [`UnitReconstructOutcome::FallbackToSource`]).
//! 2. Extracts the HIR-only `.fab` section without permitting authored program bodies or
//!    recursive local provider snapshots in the reduced transport.
//! 3. Validates the S-expression payload through F4 ([`decode_package_hir_sexp`]) against the
//!    current [`ProviderExportMap`] without relaxing standalone validation.
//! 4. Reconstructs fresh, coherent owning arenas (interner, types, resolver, HIR, and side tables)
//!    via [`radix_module::hir::artifact::reconstruct_package_unit_with_external_defs`].
//! 5. Verifies console-contract consistency and resolves every required direct provider handle
//!    (including evaluated values) strictly from the caller's current [`ProviderUnitView`].
//! 6. Reruns target admission checks via [`radix_module::driver::admit_bundle_library_unit`],
//!    preserving genuine source or target diagnostics in
//!    [`UnitReconstructOutcome::SourceError`] / [`UnitReconstructOutcome::TargetError`] instead
//!    of masking them as cache misses.
//! 7. Attaches only the required current provider handles to the admitted unit.
//!
//! Every step operates on freshly owned local allocations and immutable borrows; any failure drops
//! all partially constructed arenas immediately so zero partial state or stale bodies can leak
//! into a subsequent retry.

use std::collections::BTreeSet;
use std::fmt;

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, CarriedProviderUnit, PackageKernelTemplateAdmissions,
    ProviderUnitView, Session, SexpIrKind, admit_bundle_library_unit, peel_raw_source,
    portable_hir_payload_digest, source_load_diagnostic,
};
use radix_module::hir::artifact::reconstruct_package_unit_with_external_defs;
use radix_module::hir::{HirItemKind, HirModule};
use radix_module::lexer::Interner;
use radix_module::semantic::Resolver;
use radix_module::semantic::deprecated_io::CONSOLE;

use super::digest::{PayloadDigest, Sha256Hex};
use super::exact_hit::PackageRouteKind;
use super::hir_validation::{
    ExternalDefValidationError, ValidatedExternalDefs, decode_package_hir_sexp,
};
use super::identity::LogicalModuleId;
use super::package_record::{
    LoadedPackageRecord, PersistedModuleEntry, PersistedPackageAdmissionRecord,
};
use super::relocation::{ImportedReferenceTable, ProviderExportMap};

const WASM_BINARY_MAGIC: &[u8] = b"\0asm";

/// Discardable cache-miss reason returned when a persisted package unit cannot be reused safely.
///
/// Callers must discard the cache entry and fall back to fresh source analysis when receiving any
/// variant of this enum. Genuine source or target refusals are never mapped here.
#[derive(Debug)]
pub enum UnitReconstructMissReason {
    /// Caller supplied a CLI program override, which cannot be satisfied from cached HIR.
    CliOverrideUnsupported,
    /// Requested normalized module source path was absent from the admission record.
    ModuleNotInPackage {
        /// Normalized package-relative module source path.
        source_path: String,
    },
    /// Verified module bytes were absent from the [`LoadedPackageRecord`].
    ModuleBlobMissing {
        /// Normalized package-relative module source path.
        source_path: String,
    },
    /// Stored admission record integrity digest disagreed with the recomputed digest.
    RecordDigestMismatch {
        /// Recomputed expected digest.
        expected: Sha256Hex,
        /// Stored digest found in the record.
        found: Sha256Hex,
    },
    /// Admission record failed structural validation.
    RecordContractInvalid {
        /// Validation error description.
        detail: String,
    },
    /// Admission record did not prove all required preflight admission checks.
    AdmissionIncomplete {
        /// Deterministic list of missing or contradictory admission checks.
        reasons: Vec<String>,
    },
    /// Persisted derivation digest did not match the current build request.
    DerivationDigestMismatch {
        /// Current request derivation digest.
        expected: Sha256Hex,
        /// Persisted derivation digest.
        found: Sha256Hex,
    },
    /// Persisted effective policy digest did not match the current build request.
    PolicyDigestMismatch {
        /// Current request policy digest.
        expected: Sha256Hex,
        /// Persisted policy digest.
        found: Sha256Hex,
    },
    /// Persisted target name did not match the current build request.
    TargetMismatch {
        /// Current request target name.
        expected: String,
        /// Persisted target name.
        found: String,
    },
    /// Persisted route kind did not match the current build request.
    RouteMismatch {
        /// Current request route kind.
        expected: PackageRouteKind,
        /// Persisted route kind.
        found: PackageRouteKind,
    },
    /// Module blob bytes disagreed with the persisted [`PayloadDigest`] or admission map.
    ModuleDigestMismatch {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Digest claimed by the admission record.
        expected: PayloadDigest,
        /// Digest recomputed over the supplied bytes.
        actual: PayloadDigest,
    },
    /// Module payload violated the reduced HIR-only transport rules (e.g., `.wasm` magic or
    /// embedded authored source body).
    ForbiddenPayload {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Explanation of why the payload was refused.
        detail: String,
    },
    /// Module payload bytes were not valid UTF-8 text.
    InvalidUtf8Payload {
        /// Normalized package-relative module source path.
        source_path: String,
        /// UTF-8 decoding error description.
        detail: String,
    },
    /// Module `.fab` envelope failed to peel cleanly.
    MalformedDocumentEnvelope {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Envelope parsing failure description.
        detail: String,
    },
    /// Module `.fab` envelope did not contain a `+++ sexp hir` section.
    MissingHirSection {
        /// Normalized package-relative module source path.
        source_path: String,
    },
    /// Section marker `sha256:` payload digest disagreed with the extracted HIR section text.
    SectionDigestMismatch {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Digest recorded in the `+++ sexp hir sha256:...` header.
        expected: String,
        /// Digest recomputed from the section content.
        actual: String,
    },
    /// Supplied relocation table belonged to a different logical module.
    RelocationTableModuleMismatch {
        /// Owning module identity recorded in the admission entry.
        expected: LogicalModuleId,
        /// Consumer module identity recorded in the relocation table.
        found: LogicalModuleId,
    },
    /// F4 package-scoped relocation validation or S-expression decoding failed.
    ExternalDefValidation(ExternalDefValidationError),
    /// Reduced package snapshot unexpectedly carried recursive local provider snapshots.
    UnexpectedCarriedProviders {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Number of smuggled carried provider entries found on the artifact.
        count: usize,
    },
    /// Reconstructing owning arenas or verifying executable expression completeness failed.
    ArenaReconstructionFailed {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Reconstruction failure description.
        detail: String,
    },
    /// Cached implicit console usage disagreed with the current import contract.
    ConsoleContractMismatch {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Whether the cached resolver recorded deprecated console usage.
        cached_uses_console: bool,
        /// Whether the current import contract carries the console interface.
        current_has_console: bool,
    },
    /// Current [`ProviderUnitView`] lacked a live handle required by the reconstructed unit.
    MissingProviderHandle {
        /// Normalized package-relative module source path.
        source_path: String,
        /// Required authored import-path spelling (or implicit `norma:console`).
        import_path: String,
    },
}

impl fmt::Display for UnitReconstructMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CliOverrideUnsupported => {
                f.write_str("cached package unit cannot satisfy an explicit CLI program override")
            }
            Self::ModuleNotInPackage { source_path } => {
                write!(
                    f,
                    "module `{source_path}` is not present in the persisted package record"
                )
            }
            Self::ModuleBlobMissing { source_path } => {
                write!(
                    f,
                    "module `{source_path}` blob is missing from loaded package record"
                )
            }
            Self::RecordDigestMismatch { expected, found } => {
                write!(
                    f,
                    "admission record digest mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::RecordContractInvalid { detail } => {
                write!(f, "admission record contract invalid: {detail}")
            }
            Self::AdmissionIncomplete { reasons } => {
                write!(f, "admission record incomplete: {}", reasons.join("; "))
            }
            Self::DerivationDigestMismatch { expected, found } => {
                write!(
                    f,
                    "derivation digest mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::PolicyDigestMismatch { expected, found } => {
                write!(
                    f,
                    "policy digest mismatch: expected `{expected}`, found `{found}`"
                )
            }
            Self::TargetMismatch { expected, found } => {
                write!(f, "target mismatch: expected `{expected}`, found `{found}`")
            }
            Self::RouteMismatch { expected, found } => {
                write!(
                    f,
                    "route mismatch: expected `{}`, found `{}`",
                    expected.as_str(),
                    found.as_str()
                )
            }
            Self::ModuleDigestMismatch {
                source_path,
                expected,
                actual,
            } => write!(
                f,
                "module `{source_path}` digest mismatch: expected `{}`, found `{}`",
                expected.sha256, actual.sha256
            ),
            Self::ForbiddenPayload {
                source_path,
                detail,
            } => write!(f, "module `{source_path}` payload refused: {detail}"),
            Self::InvalidUtf8Payload {
                source_path,
                detail,
            } => write!(
                f,
                "module `{source_path}` payload is not valid UTF-8: {detail}"
            ),
            Self::MalformedDocumentEnvelope {
                source_path,
                detail,
            } => write!(
                f,
                "module `{source_path}` `.fab` envelope failed to peel: {detail}"
            ),
            Self::MissingHirSection { source_path } => {
                write!(
                    f,
                    "module `{source_path}` is missing its `+++ sexp hir` section"
                )
            }
            Self::SectionDigestMismatch {
                source_path,
                expected,
                actual,
            } => write!(
                f,
                "module `{source_path}` HIR section digest mismatch: expected `{expected}`, found `{actual}`"
            ),
            Self::RelocationTableModuleMismatch { expected, found } => write!(
                f,
                "relocation table module mismatch: expected `{}`, found `{}`",
                expected.canonical_label(),
                found.canonical_label()
            ),
            Self::ExternalDefValidation(error) => {
                write!(f, "package-scoped HIR validation failed: {error}")
            }
            Self::UnexpectedCarriedProviders { source_path, count } => write!(
                f,
                "reduced package unit `{source_path}` unexpectedly carried {count} recursive provider snapshot(s)"
            ),
            Self::ArenaReconstructionFailed {
                source_path,
                detail,
            } => write!(
                f,
                "failed to reconstruct owning arenas for `{source_path}`: {detail}"
            ),
            Self::ConsoleContractMismatch {
                source_path,
                cached_uses_console,
                current_has_console,
            } => write!(
                f,
                "module `{source_path}` implicit console mismatch (cached={cached_uses_console}, current={current_has_console})"
            ),
            Self::MissingProviderHandle {
                source_path,
                import_path,
            } => write!(
                f,
                "module `{source_path}` is missing current provider handle for `{import_path}`"
            ),
        }
    }
}

impl std::error::Error for UnitReconstructMissReason {}

/// Coherent reconstructed package unit attached to the current provider graph.
pub struct ReconstructedUnit {
    /// Normalized package-relative source path of the module.
    pub source_path: String,
    /// Owning logical module identity inside the package instance.
    pub module_id: LogicalModuleId,
    /// Live analyzed unit with fresh owning arenas, passed target admission diagnostics, and
    /// attached current provider handles (including evaluated values).
    pub unit: AnalyzedModule,
    /// Verified F4 relocation resolution and derived external-definition map.
    pub validated_external_defs: ValidatedExternalDefs,
    /// Sorted list of import-path spellings whose fresh handles were attached from the caller's
    /// current provider graph.
    pub attached_provider_keys: Vec<String>,
}

/// Outcome of attempting to reconstruct a cached package unit with current providers.
///
/// Strictly separates discardable cache entries ([`Self::FallbackToSource`]) from genuine source
/// or target refusals ([`Self::SourceError`], [`Self::TargetError`]) so real diagnostics are
/// never silently masked by cache fallback.
#[allow(clippy::large_enum_variant)] // WHY: carries the live `AnalyzedModule` on the cache-hit path.
pub enum UnitReconstructOutcome {
    /// Cache entry passed every integrity, relocation, arena, provider, and target-admission gate.
    Reconstructed(ReconstructedUnit),
    /// Cache entry is missing, corrupt, stale, incomplete, or unsupported; discard it and run
    /// fresh source analysis instead.
    FallbackToSource(UnitReconstructMissReason),
    /// Authored source metadata/envelope supplied alongside the unit failed to peel; must not be
    /// masked as a cache miss.
    SourceError(Vec<Diagnostic>),
    /// Cache entry validated and reconstructed cleanly, but current target admission rejected the
    /// unit; must not be masked as a cache miss.
    TargetError(Vec<Diagnostic>),
}

impl UnitReconstructOutcome {
    /// Returns `true` when reconstruction succeeded.
    #[must_use]
    pub const fn is_reconstructed(&self) -> bool {
        matches!(self, Self::Reconstructed(_))
    }

    /// Returns `true` when the cache entry should be discarded and rebuilt from source.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        matches!(self, Self::FallbackToSource(_))
    }

    /// Returns `true` when a genuine source or target error was preserved.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        matches!(self, Self::SourceError(_) | Self::TargetError(_))
    }
}

/// Current compilation context, policy expectations, and live provider graph supplied to
/// [`reconstruct_package_unit`].
pub struct UnitReconstructContext<'a> {
    /// Active compilation session (target, device mode, edition, locale, diagnostic policy).
    pub session: &'a Session,
    /// Per-unit analysis request carrying the current import contract.
    pub request: &'a AnalyzeRequest,
    /// Current package kernel template admissions forwarded to target admission checks.
    pub admissions: &'a PackageKernelTemplateAdmissions,
    /// Expected whole-package derivation digest for the current build request.
    pub expected_derivation_digest: &'a Sha256Hex,
    /// Expected effective policy digest for the current build request.
    pub expected_policy_digest: &'a Sha256Hex,
    /// Expected package target name (for example `"wasm"`).
    pub expected_target: &'a str,
    /// Expected driver route kind (`Build` or `Emit`).
    pub expected_route: PackageRouteKind,
    /// Optional authored source text used for diagnostic line context and frontmatter checks.
    pub source_text: Option<&'a str>,
    /// Current provider export snapshots used by F4 relocation validation.
    pub provider_exports: &'a ProviderExportMap,
    /// Current live provider handles (including evaluated values) keyed by authored import path
    /// (and implicit `norma:console` when deprecated I/O is used).
    pub current_providers: &'a ProviderUnitView,
}

/// Reconstruct one analyzed package unit from a D2 [`LoadedPackageRecord`] and F4
/// [`ImportedReferenceTable`], attaching fresh handles from `ctx.current_providers` and rerunning
/// target admission checks.
///
/// Strictly transactional: any failure drops all partially constructed arenas before returning,
/// leaving `loaded_package`, `ctx.provider_exports`, and `ctx.current_providers` untouched.
#[must_use]
pub fn reconstruct_package_unit(
    loaded_package: &LoadedPackageRecord,
    source_path: &str,
    relocation_table: &ImportedReferenceTable,
    ctx: &UnitReconstructContext<'_>,
) -> UnitReconstructOutcome {
    let record = &loaded_package.admission_record;
    let Some(entry) = record
        .manifest_metadata
        .modules
        .iter()
        .find(|candidate| candidate.source == source_path)
    else {
        return UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::ModuleNotInPackage {
                source_path: source_path.to_owned(),
            },
        );
    };
    let Some(bytes) = loaded_package.module_bytes(source_path) else {
        return UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::ModuleBlobMissing {
                source_path: source_path.to_owned(),
            },
        );
    };
    reconstruct_package_unit_from_entry(record, entry, bytes, relocation_table, ctx)
}

/// Reconstruct one analyzed package unit directly from a persisted admission record, module
/// entry, verified document bytes, and F4 relocation table.
///
/// Strictly transactional: any failure drops all partially constructed arenas before returning.
#[must_use]
pub fn reconstruct_package_unit_from_entry(
    record: &PersistedPackageAdmissionRecord,
    entry: &PersistedModuleEntry,
    bytes: &[u8],
    relocation_table: &ImportedReferenceTable,
    ctx: &UnitReconstructContext<'_>,
) -> UnitReconstructOutcome {
    let no_allowed_external = BTreeSet::new();
    reconstruct_package_unit_from_entry_with_external_providers(
        record,
        entry,
        bytes,
        relocation_table,
        &no_allowed_external,
        ctx,
    )
}

/// Reconstruct one analyzed package unit while permitting only the explicitly named non-local
/// external library provider spellings in `artifact.provider_units` (`#344`).
///
/// Reduced package transport still strictly forbids recursive local provider snapshots: any
/// carried provider key absent from `allowed_external_providers` fails closed with
/// [`UnitReconstructMissReason::UnexpectedCarriedProviders`].
#[must_use]
pub fn reconstruct_package_unit_from_entry_with_external_providers(
    record: &PersistedPackageAdmissionRecord,
    entry: &PersistedModuleEntry,
    bytes: &[u8],
    relocation_table: &ImportedReferenceTable,
    allowed_external_providers: &BTreeSet<String>,
    ctx: &UnitReconstructContext<'_>,
) -> UnitReconstructOutcome {
    if let Err(reason) = verify_record_and_payload(record, entry, bytes, relocation_table, ctx) {
        return UnitReconstructOutcome::FallbackToSource(reason);
    }

    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            return UnitReconstructOutcome::FallbackToSource(
                UnitReconstructMissReason::InvalidUtf8Payload {
                    source_path: entry.source.clone(),
                    detail: error.to_string(),
                },
            );
        }
    };
    let sexp_content = match extract_hir_only_section(&entry.source, text) {
        Ok(content) => content,
        Err(reason) => return UnitReconstructOutcome::FallbackToSource(reason),
    };

    crate::analyze::phase_counts::record_hir_document_decode();
    let (artifact, validated_external_defs) =
        match decode_package_hir_sexp(sexp_content, relocation_table, ctx.provider_exports) {
            Ok(pair) => pair,
            Err(error) => {
                return UnitReconstructOutcome::FallbackToSource(
                    UnitReconstructMissReason::ExternalDefValidation(error),
                );
            }
        };

    // Reduced package transport must never reintroduce recursive local provider snapshots.
    // Callers with verified external library imports may explicitly allow only those non-local
    // spellings; every other carried key fails closed.
    let unexpected_count = artifact
        .provider_units
        .keys()
        .filter(|key| !allowed_external_providers.contains(key.as_str()))
        .count();
    if unexpected_count > 0 {
        return UnitReconstructOutcome::FallbackToSource(
            UnitReconstructMissReason::UnexpectedCarriedProviders {
                source_path: entry.source.clone(),
                count: unexpected_count,
            },
        );
    }

    let mut unit = match reconstruct_package_unit_with_external_defs(
        artifact,
        &validated_external_defs.external_defs,
    ) {
        Ok(unit) => unit,
        Err(error) => {
            return UnitReconstructOutcome::FallbackToSource(
                UnitReconstructMissReason::ArenaReconstructionFailed {
                    source_path: entry.source.clone(),
                    detail: error.to_string(),
                },
            );
        }
    };

    let attached_providers = match collect_and_verify_current_providers(
        &entry.source,
        &unit,
        ctx.request,
        ctx.current_providers,
        allowed_external_providers,
    ) {
        Ok(providers) => providers,
        Err(reason) => return UnitReconstructOutcome::FallbackToSource(reason),
    };

    radix_module::hir::artifact::reconstruct_unit_space_domains_with_providers(
        &unit.hir,
        &mut unit.types,
        &mut unit.resolver,
        &mut unit.interner,
        &attached_providers,
        &ctx.request.contract.file_interfaces,
    );

    let source_text = ctx.source_text.unwrap_or("");
    if ctx.source_text.is_some()
        && let Err(load_error) = peel_raw_source(&entry.source, source_text)
    {
        return UnitReconstructOutcome::SourceError(vec![source_load_diagnostic(
            &entry.source,
            &load_error,
        )]);
    }

    let mut admitted_unit = match admit_bundle_library_unit(
        ctx.session,
        &entry.source,
        source_text,
        ctx.request,
        ctx.admissions,
        unit,
    ) {
        Ok(unit) => unit,
        Err(diagnostics) => return UnitReconstructOutcome::TargetError(diagnostics),
    };

    let attached_provider_keys: Vec<String> = attached_providers
        .iter()
        .map(|(path, _)| path.to_owned())
        .collect();
    admitted_unit.provider_units = attached_providers;

    UnitReconstructOutcome::Reconstructed(ReconstructedUnit {
        source_path: entry.source.clone(),
        module_id: entry.artifact.module.clone(),
        unit: admitted_unit,
        validated_external_defs,
        attached_provider_keys,
    })
}

fn verify_record_and_payload(
    record: &PersistedPackageAdmissionRecord,
    entry: &PersistedModuleEntry,
    bytes: &[u8],
    relocation_table: &ImportedReferenceTable,
    ctx: &UnitReconstructContext<'_>,
) -> Result<(), UnitReconstructMissReason> {
    if ctx.request.cli_program.is_some() {
        return Err(UnitReconstructMissReason::CliOverrideUnsupported);
    }

    let expected_record_digest = record.compute_record_digest();
    if record.record_digest != expected_record_digest {
        return Err(UnitReconstructMissReason::RecordDigestMismatch {
            expected: expected_record_digest,
            found: record.record_digest.clone(),
        });
    }
    if let Err(error) = record.validate() {
        return Err(UnitReconstructMissReason::RecordContractInvalid {
            detail: error.to_string(),
        });
    }
    let incomplete = record.admission.incomplete_reasons();
    if !incomplete.is_empty() {
        return Err(UnitReconstructMissReason::AdmissionIncomplete {
            reasons: incomplete,
        });
    }
    if record.exact_key.derivation_digest != *ctx.expected_derivation_digest {
        return Err(UnitReconstructMissReason::DerivationDigestMismatch {
            expected: ctx.expected_derivation_digest.clone(),
            found: record.exact_key.derivation_digest.clone(),
        });
    }
    if record.policy.digest != *ctx.expected_policy_digest {
        return Err(UnitReconstructMissReason::PolicyDigestMismatch {
            expected: ctx.expected_policy_digest.clone(),
            found: record.policy.digest.clone(),
        });
    }
    if record.exact_key.policy_digest != *ctx.expected_policy_digest {
        return Err(UnitReconstructMissReason::PolicyDigestMismatch {
            expected: ctx.expected_policy_digest.clone(),
            found: record.exact_key.policy_digest.clone(),
        });
    }
    if record.manifest_metadata.target != ctx.expected_target {
        return Err(UnitReconstructMissReason::TargetMismatch {
            expected: ctx.expected_target.to_owned(),
            found: record.manifest_metadata.target.clone(),
        });
    }
    if record.exact_key.target != ctx.expected_target {
        return Err(UnitReconstructMissReason::TargetMismatch {
            expected: ctx.expected_target.to_owned(),
            found: record.exact_key.target.clone(),
        });
    }
    if record.manifest_metadata.route != ctx.expected_route {
        return Err(UnitReconstructMissReason::RouteMismatch {
            expected: ctx.expected_route,
            found: record.manifest_metadata.route,
        });
    }
    if record.exact_key.route != ctx.expected_route {
        return Err(UnitReconstructMissReason::RouteMismatch {
            expected: ctx.expected_route,
            found: record.exact_key.route,
        });
    }
    if bytes.starts_with(WASM_BINARY_MAGIC) {
        return Err(UnitReconstructMissReason::ForbiddenPayload {
            source_path: entry.source.clone(),
            detail: "WebAssembly binary payload is not valid in the IR cache".to_owned(),
        });
    }
    let actual_digest = PayloadDigest::compute(bytes, entry.payload_digest.encoding);
    if actual_digest != entry.payload_digest {
        return Err(UnitReconstructMissReason::ModuleDigestMismatch {
            source_path: entry.source.clone(),
            expected: entry.payload_digest.clone(),
            actual: actual_digest,
        });
    }
    if let Some(emitted) = record.admission.emitted_module_digests.get(&entry.source) {
        if *emitted != actual_digest {
            return Err(UnitReconstructMissReason::ModuleDigestMismatch {
                source_path: entry.source.clone(),
                expected: emitted.clone(),
                actual: actual_digest,
            });
        }
    } else {
        return Err(UnitReconstructMissReason::AdmissionIncomplete {
            reasons: vec![format!(
                "emitted_module_digests missing entry for `{}`",
                entry.source
            )],
        });
    }
    if relocation_table.consumer_module != entry.artifact.module {
        return Err(UnitReconstructMissReason::RelocationTableModuleMismatch {
            expected: entry.artifact.module.clone(),
            found: relocation_table.consumer_module.clone(),
        });
    }
    Ok(())
}

fn extract_hir_only_section<'a>(
    source_path: &str,
    text: &'a str,
) -> Result<&'a str, UnitReconstructMissReason> {
    let peeled = peel_raw_source(source_path, text).map_err(|error| {
        UnitReconstructMissReason::MalformedDocumentEnvelope {
            source_path: source_path.to_owned(),
            detail: error.to_string(),
        }
    })?;
    if peeled.has_program || peeled.test.is_some() {
        return Err(UnitReconstructMissReason::ForbiddenPayload {
            source_path: source_path.to_owned(),
            detail: "expected HIR-only package document without authored program".to_owned(),
        });
    }
    let Some(section) = peeled
        .ir_sections()
        .into_iter()
        .find(|candidate| candidate.kind == SexpIrKind::Hir)
    else {
        return Err(UnitReconstructMissReason::MissingHirSection {
            source_path: source_path.to_owned(),
        });
    };
    if let Some(expected) = section.digest {
        let actual = portable_hir_payload_digest(section.content);
        if actual != expected {
            return Err(UnitReconstructMissReason::SectionDigestMismatch {
                source_path: source_path.to_owned(),
                expected: expected.to_owned(),
                actual,
            });
        }
    }
    Ok(section.content)
}

fn collect_required_provider_keys(
    hir: &HirModule,
    interner: &Interner,
    resolver: &Resolver,
) -> BTreeSet<String> {
    let mut required = BTreeSet::new();
    if resolver.deprecated_io_console(interner).is_some() {
        required.insert(CONSOLE.to_owned());
    }
    for item in &hir.items {
        if let HirItemKind::Import(import) = &item.kind
            && import.target.is_none()
        {
            required.insert(interner.resolve(import.path).to_owned());
        }
    }
    required
}

fn collect_and_verify_current_providers(
    source_path: &str,
    unit: &AnalyzedModule,
    request: &AnalyzeRequest,
    current_providers: &ProviderUnitView,
    allowed_external_providers: &BTreeSet<String>,
) -> Result<ProviderUnitView, UnitReconstructMissReason> {
    let cached_uses_console = unit
        .resolver
        .deprecated_io_console(&unit.interner)
        .is_some();
    let current_has_console = request.contract.file_interfaces.contains_key(CONSOLE);
    if cached_uses_console != current_has_console {
        return Err(UnitReconstructMissReason::ConsoleContractMismatch {
            source_path: source_path.to_owned(),
            cached_uses_console,
            current_has_console,
        });
    }

    let required = collect_required_provider_keys(&unit.hir, &unit.interner, &unit.resolver);
    let mut attached = ProviderUnitView::default();
    for import_path in required {
        let carried = current_providers.get(&import_path).or_else(|| {
            allowed_external_providers
                .contains(&import_path)
                .then(|| unit.provider_units.get(&import_path))
                .flatten()
        });
        let Some(carried) = carried else {
            return Err(UnitReconstructMissReason::MissingProviderHandle {
                source_path: source_path.to_owned(),
                import_path,
            });
        };
        if import_path == CONSOLE && !matches!(carried, CarriedProviderUnit::Unit(_)) {
            return Err(UnitReconstructMissReason::MissingProviderHandle {
                source_path: source_path.to_owned(),
                import_path,
            });
        }
        attached.insert(&import_path, carried.clone());
    }
    Ok(attached)
}

#[cfg(test)]
#[path = "unit_reconstruct_test.rs"]
mod unit_reconstruct_test;
