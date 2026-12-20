//! Combined G1–G4 invalidation composition and published IR cache allowlist (G5, #349).
//!
//! After the four dependency extensions — linked compile-time reads (G1, `#345`), imported
//! templates, field-walk templates, and default expressions (G2, `#346`), caller-driven device
//! demand (G3, `#347`), and structured diagnostic replay for warning-bearing hits (G4, `#348`) —
//! this module provides:
//!
//! 1. The explicit, versioned **allowlist** ([`ir_cache_allowlist`]) of admitted incremental
//!    classes, distinguishing classes wired end-to-end in the live `FABER_IR_CACHE=1` CLI driver
//!    from library-verified G1–G4 classes pending CLI driver wiring.
//! 2. The explicit list of **cold-path exclusions** ([`ir_cache_cold_path_exclusions`]) that still
//!    route conservatively to cold analysis with rationale.
//! 3. [`evaluate_combined_eligibility`], a pure fail-closed conjunction across G1–G4 verdicts plus
//!    structural mutation flags (provider deletion, invalid intermediate revisions, command/mode
//!    changes, untracked dependencies, and warning-bearing builds lacking verified replay).
//!
//! Any single conservative miss, untracked dependency, deleted provider, intermediate error, or
//! mode change forces [`CombinedDecision::ConservativeMiss`]. Any tracked invalidation without a
//! conservative miss forces [`CombinedDecision::Invalidate`]. Reuse is permitted **only** when
//! every supplied check proves reuse.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::{
    ComptimeReevaluateReason, ComptimeReuseVerdict, ComptimeUnknownReadReason,
    DemandFallbackReason, DeviceDemandReuseVerdict, DiagnosticReplayEligibility,
    DiagnosticReplayMissReason, DownstreamFoldVerdict, DownstreamInvalidationReason,
    TemplateInvalidationReason, TemplateMissReason, TemplateReuseVerdict,
};

/// Schema version of the G5 combined allowlist and eligibility evaluator contract.
pub const ALLOWLIST_SCHEMA_VERSION: u32 = 1;

/// Integration layer where an admitted eligibility class is currently verified and enforced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllowlistLayer {
    /// Enforced live in the opt-in `FABER_IR_CACHE=1` CLI driver as well as library APIs.
    LiveCliAndLibrary,
    /// Verified at the `radix-program` library layer; live CLI driver stays conservative until wired.
    LibraryVerifiedPendingDriverWiring,
}

impl AllowlistLayer {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LiveCliAndLibrary => "live_cli_and_library",
            Self::LibraryVerifiedPendingDriverWiring => "library_verified_pending_driver_wiring",
        }
    }
}

/// Named eligibility class admitted by the v1 IR cache or G1–G4 dependency extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EligibilityClass {
    /// Whole-package exact hit for warning-free reduced HIR-only Wasm `build`/`emit` (`D5`).
    ExactHitWasmPackage,
    /// Per-module verified HIR transport blob reuse for unaffected modules (`F1`).
    TransportReuseUnchangedModules,
    /// Summary-backed frontend skipping for declaration-only non-device modules (`F2`).
    FrontendSkipNonDeviceDeclOnly,
    /// Validated lazy body reload for mixed package builds (`F6`).
    LazyReloadMixedBuild,
    /// Linked compile-time read closure tracking for `comptime` / `praefixum` (`G1`, `#345`).
    ComptimeLinkedReadClosure,
    /// Downstream skip after compile-time republication proves equal folded facts (`G1`, `#345`).
    ComptimeFoldedRepublicationSkip,
    /// Imported generic function/type templates and `field_walk_template` body deps (`G2`, `#346`).
    TemplateGenericAndFieldWalk,
    /// Imported struct/variant field defaults and callable parameter defaults (`G2`, `#346`).
    StructAndParamDefaults,
    /// Caller-driven device demand tracking for dual-called helpers (`G3`, `#347`).
    DeviceDemandDualCalledHelpers,
    /// Structured diagnostic replay for warning-bearing hits under live policy/locale (`G4`, `#348`).
    DiagnosticReplayWarningBearing,
}

impl EligibilityClass {
    /// Canonical lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactHitWasmPackage => "exact_hit_wasm_package",
            Self::TransportReuseUnchangedModules => "transport_reuse_unchanged_modules",
            Self::FrontendSkipNonDeviceDeclOnly => "frontend_skip_non_device_decl_only",
            Self::LazyReloadMixedBuild => "lazy_reload_mixed_build",
            Self::ComptimeLinkedReadClosure => "comptime_linked_read_closure",
            Self::ComptimeFoldedRepublicationSkip => "comptime_folded_republication_skip",
            Self::TemplateGenericAndFieldWalk => "template_generic_and_field_walk",
            Self::StructAndParamDefaults => "struct_and_param_defaults",
            Self::DeviceDemandDualCalledHelpers => "device_demand_dual_called_helpers",
            Self::DiagnosticReplayWarningBearing => "diagnostic_replay_warning_bearing",
        }
    }
}

/// Published metadata entry describing one admitted eligibility class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllowlistEntry {
    /// Named eligibility class.
    pub class: EligibilityClass,
    /// Tracking issue reference (e.g. `"#345"`).
    pub issue: &'static str,
    /// Current enforcement layer.
    pub layer: AllowlistLayer,
    /// Mandatory preconditions for admission.
    pub preconditions: &'static str,
    /// Fail-closed behavior when any precondition is not met.
    pub fallback: &'static str,
}

/// Named construct or condition that intentionally remains on the cold path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColdPathExclusion {
    /// Compile-time reads referencing missing providers, unresolved bindings, or untracked reads.
    UntrackedOrDynamicComptimeRead,
    /// Republished compile-time fold whose exported constants or semantic digest cannot be proven equal.
    UnprovenFoldedExportOrDigest,
    /// Unavailable template bodies, missing generic call witnesses, or indirect template refs.
    UnavailableOrIndirectTemplateBody,
    /// Entryless packages with unknown external callers, unresolved import demand, or missing provider summaries.
    EntrylessOrUnresolvedDeviceDemand,
    /// Device/numerical policy switches (`safe`, `deterministic`, `device_mode`, `target`) or qualification refusals.
    DevicePolicyOrQualificationRefusal,
    /// Incomplete suppressed facts, source coordinate shifts, lint/deprecation changes, or unknown diagnostic args.
    IncompleteDiagnosticFactsOrShift,
    /// Failed provider compilation or any untracked external/dynamic dependency.
    FailedProviderOrUntrackedDependency,
    /// Intermediate revision containing syntax or type errors.
    SyntaxOrTypeErrorIntermediate,
    /// Deleted, renamed, or missing imported provider module.
    DeletedOrRenamedProvider,
    /// Changed CLI command, target, warning policy, locale, or cache bypass flag.
    ChangedCommandOrTargetMode,
    /// Full local-provider carriage plugins or mismatched IR schema versions.
    FullCarriageOrSchemaMismatch,
    /// Signed input documents carrying a terminal `+++ signature` trailer.
    SignedInputTrailer,
    /// Non-Wasm targets, standalone single-file builds/emits, `check`, `test`, stdin, `--library`, `--cache`.
    NonWasmOrStandaloneRoute,
    /// Experimental BFAB wire transport (`FABER_EXPERIMENTAL_BFAB=1`).
    BfabExperimental,
}

impl ColdPathExclusion {
    /// Canonical lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UntrackedOrDynamicComptimeRead => "untracked_or_dynamic_comptime_read",
            Self::UnprovenFoldedExportOrDigest => "unproven_folded_export_or_digest",
            Self::UnavailableOrIndirectTemplateBody => "unavailable_or_indirect_template_body",
            Self::EntrylessOrUnresolvedDeviceDemand => "entryless_or_unresolved_device_demand",
            Self::DevicePolicyOrQualificationRefusal => "device_policy_or_qualification_refusal",
            Self::IncompleteDiagnosticFactsOrShift => "incomplete_diagnostic_facts_or_shift",
            Self::FailedProviderOrUntrackedDependency => "failed_provider_or_untracked_dependency",
            Self::SyntaxOrTypeErrorIntermediate => "syntax_or_type_error_intermediate",
            Self::DeletedOrRenamedProvider => "deleted_or_renamed_provider",
            Self::ChangedCommandOrTargetMode => "changed_command_or_target_mode",
            Self::FullCarriageOrSchemaMismatch => "full_carriage_or_schema_mismatch",
            Self::SignedInputTrailer => "signed_input_trailer",
            Self::NonWasmOrStandaloneRoute => "non_wasm_or_standalone_route",
            Self::BfabExperimental => "bfab_experimental",
        }
    }
}

/// Published metadata entry describing one excluded cold-path case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColdPathExclusionEntry {
    /// Named excluded construct or condition.
    pub exclusion: ColdPathExclusion,
    /// Originating issue reference.
    pub issue: &'static str,
    /// Why this case cannot safely reuse cached incremental results.
    pub reason: &'static str,
    /// Observed safe fallback behavior.
    pub behavior: &'static str,
}

const ALLOWLIST_ENTRIES: &[AllowlistEntry] = &[
    AllowlistEntry {
        class: EligibilityClass::ExactHitWasmPackage,
        issue: "#332",
        layer: AllowlistLayer::LiveCliAndLibrary,
        preconditions: "FABER_IR_CACHE=1; Wasm package build/emit; reduced HIR-only plugin; matching schema; warning-free; zero drift",
        fallback: "Full cold analysis and atomic publish (fail-open on I/O faults)",
    },
    AllowlistEntry {
        class: EligibilityClass::TransportReuseUnchangedModules,
        issue: "#338",
        layer: AllowlistLayer::LiveCliAndLibrary,
        preconditions: "Verified cached HIR blob matching own-unit wire digest and retained provider closure digest",
        fallback: "Re-encode and publish only affected module documents",
    },
    AllowlistEntry {
        class: EligibilityClass::FrontendSkipNonDeviceDeclOnly,
        issue: "#339",
        layer: AllowlistLayer::LiveCliAndLibrary,
        preconditions: "Warning-free; non-device; zero comptime/generic/default; unchanged external inputs, policy, semantic digests, import contracts, and route facts",
        fallback: "Analyze affected module(s) from source with exact diagnostic parity",
    },
    AllowlistEntry {
        class: EligibilityClass::LazyReloadMixedBuild,
        issue: "#344",
        layer: AllowlistLayer::LiveCliAndLibrary,
        preconditions: "Verified cached provider blob matching schema, policy, and summary digest; zero partial-arena leaks on error",
        fallback: "Discard reload context and fall back to clean source analysis",
    },
    AllowlistEntry {
        class: EligibilityClass::ComptimeLinkedReadClosure,
        issue: "#345",
        layer: AllowlistLayer::LibraryVerifiedPendingDriverWiring,
        preconditions: "Complete pre-eval transitive body/const/insere read manifest with verified digest and authored-vs-shadow flag",
        fallback: "ComptimeReuseVerdict::ClosureInvalidation forces cold path",
    },
    AllowlistEntry {
        class: EligibilityClass::ComptimeFoldedRepublicationSkip,
        issue: "#345",
        layer: AllowlistLayer::LibraryVerifiedPendingDriverWiring,
        preconditions: "Both baseline and republished manifests complete with proven-equal folded const exports and semantic interface digest",
        fallback: "DownstreamFoldVerdict::MustInvalidate invalidates downstream consumers",
    },
    AllowlistEntry {
        class: EligibilityClass::TemplateGenericAndFieldWalk,
        issue: "#346",
        layer: AllowlistLayer::LibraryVerifiedPendingDriverWiring,
        preconditions: "Complete TemplateDepRecord with concrete type/size/policy args, own body digest, transitive helper digests, and policy digest",
        fallback: "TemplateReuseVerdict::ConservativeMiss or Invalidated",
    },
    AllowlistEntry {
        class: EligibilityClass::StructAndParamDefaults,
        issue: "#346",
        layer: AllowlistLayer::LibraryVerifiedPendingDriverWiring,
        preconditions: "Complete default expression digest and transitive helper closure; ordinary non-defaulted callers stay unaffected",
        fallback: "TemplateReuseVerdict::ConservativeMiss or Invalidated",
    },
    AllowlistEntry {
        class: EligibilityClass::DeviceDemandDualCalledHelpers,
        issue: "#347",
        layer: AllowlistLayer::LibraryVerifiedPendingDriverWiring,
        preconditions: "Complete DeviceDemandSnapshot; matching device/numerical policy profile; resolved entry graph; zero qualification refusals",
        fallback: "DeviceDemandReuseVerdict::FullFallback triggers fresh qualification",
    },
    AllowlistEntry {
        class: EligibilityClass::DiagnosticReplayWarningBearing,
        issue: "#348",
        layer: AllowlistLayer::LibraryVerifiedPendingDriverWiring,
        preconditions: "Complete suppressed facts; exact source SHA-256 and 1-based line/col coordinates; matching edition/lint/deprecation/scope policy; known arg keys; fresh LocalePack render",
        fallback: "DiagnosticReplayEligibility::Miss forces cold analysis",
    },
];

const COLD_PATH_EXCLUSIONS: &[ColdPathExclusionEntry] = &[
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::UntrackedOrDynamicComptimeRead,
        issue: "#345",
        reason: "Missing provider node, unresolved binding, or unreadable embedded input makes read closure incomplete",
        behavior: "ComptimeReuseVerdict::ClosureInvalidation -> cold analysis",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::UnprovenFoldedExportOrDigest,
        issue: "#345",
        reason: "Folded export value or republished semantic interface digest cannot be proven equal to baseline",
        behavior: "DownstreamFoldVerdict::MustInvalidate -> re-analyze downstream consumers",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::UnavailableOrIndirectTemplateBody,
        issue: "#346",
        reason: "Missing generic call witness, unavailable template body, or indirect reference prevents sound body digesting",
        behavior: "TemplateReuseVerdict::ConservativeMiss -> cold analysis",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::EntrylessOrUnresolvedDeviceDemand,
        issue: "#347",
        reason: "Unknown external callers, cycles, missing provider summaries, or unresolved demand edges break reverse-dependency completeness",
        behavior: "DeviceDemandReuseVerdict::FullFallback -> full fresh qualification",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::DevicePolicyOrQualificationRefusal,
        issue: "#347",
        reason: "Changes to safe, deterministic, device_mode, target, authored-form flags, or qualification refusals alter clone legality",
        behavior: "DeviceDemandReuseVerdict::FullFallback -> full fresh qualification",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::IncompleteDiagnosticFactsOrShift,
        issue: "#348",
        reason: "Incomplete suppressed facts, byte/line/col shifts, edition/deprecation/scope changes, or unknown arg keys risk stale diagnostics",
        behavior: "DiagnosticReplayEligibility::Miss -> cold analysis",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::FailedProviderOrUntrackedDependency,
        issue: "#348",
        reason: "Failed providers or untracked dependencies can suppress or duplicate downstream diagnostics",
        behavior: "ConservativeMiss -> cold analysis",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::SyntaxOrTypeErrorIntermediate,
        issue: "#349",
        reason: "Invalid intermediate revisions must not publish partial generations or poison subsequent repaired builds",
        behavior: "ConservativeMiss; clean diagnostic parity; store retains last valid generation",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::DeletedOrRenamedProvider,
        issue: "#349",
        reason: "Missing provider breaks module graph, import contracts, and reverse demand edges",
        behavior: "ConservativeMiss; exact missing-import diagnostic parity",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::ChangedCommandOrTargetMode,
        issue: "#349",
        reason: "Switching between build/emit/check/test, target, --deny-warnings, locale, or bypass flags changes observable outputs or policy",
        behavior: "ConservativeMiss or bypass; policy/route mismatch prevents false hits",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::FullCarriageOrSchemaMismatch,
        issue: "#365",
        reason: "Old plugins with package_omit_local_providers=false or mismatched HIR schema versions violate v1 wire contract",
        behavior: "Refused before cache reuse (schema mismatch exits before plugin launch)",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::SignedInputTrailer,
        issue: "#365",
        reason: "Documents carrying terminal +++ signature trailers must preserve signed bytes verbatim",
        behavior: "SignedInputPolicy::Refuse; live CLI exits with zero cache store created",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::NonWasmOrStandaloneRoute,
        issue: "#365",
        reason: "Core v1 CLI driver only enables Wasm whole-package build/emit without stdin, --library, or --cache",
        behavior: "is_v1_route_candidate returns false; no cache store created",
    },
    ColdPathExclusionEntry {
        exclusion: ColdPathExclusion::BfabExperimental,
        issue: "#355",
        reason: "BFAB v1 decision is REVISE; compact single-line HIR text remains the production format",
        behavior: "Frontend skip disabled when FABER_EXPERIMENTAL_BFAB=1",
    },
];

/// Return the complete published allowlist of admitted IR cache eligibility classes.
#[must_use]
pub const fn ir_cache_allowlist() -> &'static [AllowlistEntry] {
    ALLOWLIST_ENTRIES
}

/// Return the complete published list of constructs that remain on the cold path.
#[must_use]
pub const fn ir_cache_cold_path_exclusions() -> &'static [ColdPathExclusionEntry] {
    COLD_PATH_EXCLUSIONS
}

/// Tag identifying which G1–G4 extension class contributed to an admitted combined reuse decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CombinedReuseClass {
    /// G1 linked compile-time read closure matched baseline.
    ComptimeReadClosure,
    /// G1 downstream fold republication proved equal facts.
    ComptimeDownstreamFold,
    /// G2 imported template / field-walk / default deps matched baseline.
    TemplateAndDefaults,
    /// G3 caller-driven device demand allowed targeted incremental qualification.
    DeviceDemand,
    /// G4 structured diagnostic replay proved exact warning-bearing parity.
    DiagnosticReplay,
}

/// Typed fail-closed reason forcing [`CombinedDecision::ConservativeMiss`] (cold path).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CombinedMissReason {
    /// G1 comptime read closure was incomplete, corrupted, or untracked.
    ComptimeClosureInvalidation {
        /// Sorted fail-closed reasons from G1.
        reasons: Vec<ComptimeUnknownReadReason>,
    },
    /// G2 template/default evidence was unavailable, indirect, or invalid.
    TemplateConservativeMiss {
        /// Sorted fail-closed reasons from G2.
        reasons: Vec<TemplateMissReason>,
    },
    /// G3 device demand evidence or policy forced full fresh qualification.
    DeviceDemandFullFallback {
        /// Sorted fallback reasons from G3.
        reasons: Vec<DemandFallbackReason>,
    },
    /// G4 warning-bearing diagnostic replay failed closed.
    DiagnosticReplayMiss {
        /// Fail-closed reasons from G4.
        reasons: Vec<DiagnosticReplayMissReason>,
    },
    /// Warning-bearing hit had no verified diagnostic replay decision attached.
    WarningBearingWithoutReplay,
    /// At least one untracked or dynamic dependency was observed.
    UntrackedDependency,
    /// An imported provider module was deleted or removed.
    ProviderDeleted,
    /// Current revision contains a syntax or type error (invalid intermediate state).
    IntermediateErrorActive,
    /// Command mode, target, warning policy, locale, or bypass configuration changed.
    CommandOrModeChanged,
    /// No subsystem verdict positively proved eligibility for reuse (fail-closed on empty inputs).
    NoPositiveReuseEvidence,
}

impl fmt::Display for CombinedMissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ComptimeClosureInvalidation { reasons } => {
                write!(
                    f,
                    "comptime closure invalidation ({} reason(s))",
                    reasons.len()
                )
            }
            Self::TemplateConservativeMiss { reasons } => {
                write!(
                    f,
                    "template conservative miss ({} reason(s))",
                    reasons.len()
                )
            }
            Self::DeviceDemandFullFallback { reasons } => {
                write!(
                    f,
                    "device demand full fallback ({} reason(s))",
                    reasons.len()
                )
            }
            Self::DiagnosticReplayMiss { reasons } => {
                write!(f, "diagnostic replay miss ({} reason(s))", reasons.len())
            }
            Self::WarningBearingWithoutReplay => {
                f.write_str("warning-bearing hit without verified diagnostic replay")
            }
            Self::UntrackedDependency => f.write_str("untracked dependency observed"),
            Self::ProviderDeleted => f.write_str("imported provider deleted"),
            Self::IntermediateErrorActive => f.write_str("invalid intermediate revision active"),
            Self::CommandOrModeChanged => f.write_str("command or target mode changed"),
            Self::NoPositiveReuseEvidence => {
                f.write_str("no positive subsystem reuse evidence provided")
            }
        }
    }
}

/// Typed tracked change forcing [`CombinedDecision::Invalidate`] (never serving stale results).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CombinedInvalidationReason {
    /// G1 tracked compile-time input changed and requires re-evaluation.
    ComptimeMustReevaluate {
        /// Sorted reasons requiring comptime re-evaluation.
        reasons: Vec<ComptimeReevaluateReason>,
    },
    /// G1 republished folded facts changed or could not be proven equal.
    ComptimeDownstreamFoldChanged {
        /// Downstream invalidation reason from G1.
        reason: DownstreamInvalidationReason,
    },
    /// G2 tracked template, field-walk, helper, default, or key changed.
    TemplateInvalidated {
        /// Sorted invalidation reasons from G2.
        reasons: Vec<TemplateInvalidationReason>,
    },
}

/// Combined inputs supplied to [`evaluate_combined_eligibility`].
#[allow(clippy::struct_excessive_bools)] // WHY: each flag represents an independent fail-closed mutation gate.
#[derive(Debug, Clone, Copy, Default)]
pub struct CombinedInputs<'a> {
    /// Optional G1 compile-time read closure reuse verdict.
    pub comptime: Option<&'a ComptimeReuseVerdict>,
    /// Optional G1 downstream fold republication verdict.
    pub downstream_fold: Option<&'a DownstreamFoldVerdict>,
    /// Optional G2 template/default dependency reuse verdict.
    pub template: Option<&'a TemplateReuseVerdict>,
    /// Optional G3 caller-driven device demand reuse verdict.
    pub device_demand: Option<&'a DeviceDemandReuseVerdict>,
    /// Optional G4 warning-bearing diagnostic replay eligibility verdict.
    pub diagnostic_replay: Option<&'a DiagnosticReplayEligibility>,
    /// Whether the build/hit carries at least one warning-level diagnostic.
    pub warning_bearing: bool,
    /// Whether any untracked or dynamic dependency was observed.
    pub untracked_dependency: bool,
    /// Whether a previously imported provider module was deleted or removed.
    pub provider_deleted: bool,
    /// Whether the current revision has an active syntax or type error.
    pub intermediate_error_active: bool,
    /// Whether the command, target, warning policy, locale, or cache bypass mode changed.
    pub mode_changed: bool,
}

/// Fail-closed combined decision produced by [`evaluate_combined_eligibility`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case", deny_unknown_fields)]
pub enum CombinedDecision {
    /// Every supplied G1–G4 check proved reuse and zero conservative gates fired.
    Reuse {
        /// Sorted list of G1–G4 classes that proved reuse.
        admitted_classes: Vec<CombinedReuseClass>,
        /// `true` when warning-bearing replay was explicitly verified.
        warning_bearing_replay: bool,
    },
    /// Zero conservative misses occurred, but at least one tracked dependency changed.
    Invalidate {
        /// Sorted invalidation reasons requiring recomputation.
        reasons: Vec<CombinedInvalidationReason>,
    },
    /// At least one fail-closed gate fired; route conservatively to the cold path.
    ConservativeMiss {
        /// Sorted conservative miss reasons forcing the cold path.
        reasons: Vec<CombinedMissReason>,
    },
}

impl CombinedDecision {
    /// Returns `true` only when incremental reuse is permitted.
    #[must_use]
    pub const fn is_reuse(&self) -> bool {
        matches!(self, Self::Reuse { .. })
    }

    /// Returns `true` when tracked invalidation is required.
    #[must_use]
    pub const fn is_invalidate(&self) -> bool {
        matches!(self, Self::Invalidate { .. })
    }

    /// Returns `true` when conservative fallback to the cold path is required.
    #[must_use]
    pub const fn is_conservative_miss(&self) -> bool {
        matches!(self, Self::ConservativeMiss { .. })
    }
}

/// Compose G1–G4 verdicts and structural mutation gates with strict fail-closed conjunction.
///
/// Precedence:
/// 1. Any conservative miss gate or subsystem fallback yields
///    [`CombinedDecision::ConservativeMiss`].
/// 2. Any tracked change yields [`CombinedDecision::Invalidate`].
/// 3. Only when every supplied verdict proves reuse does this return [`CombinedDecision::Reuse`].
#[must_use]
pub fn evaluate_combined_eligibility(inputs: &CombinedInputs<'_>) -> CombinedDecision {
    let mut miss_reasons = Vec::new();
    let mut invalidations = BTreeSet::new();
    let mut admitted = BTreeSet::new();
    let mut warning_bearing_replay = false;

    if inputs.untracked_dependency {
        miss_reasons.push(CombinedMissReason::UntrackedDependency);
    }
    if inputs.provider_deleted {
        miss_reasons.push(CombinedMissReason::ProviderDeleted);
    }
    if inputs.intermediate_error_active {
        miss_reasons.push(CombinedMissReason::IntermediateErrorActive);
    }
    if inputs.mode_changed {
        miss_reasons.push(CombinedMissReason::CommandOrModeChanged);
    }

    if let Some(verdict) = inputs.comptime {
        match verdict {
            ComptimeReuseVerdict::Unchanged => {
                admitted.insert(CombinedReuseClass::ComptimeReadClosure);
            }
            ComptimeReuseVerdict::MustReevaluate { reasons } => {
                invalidations.insert(CombinedInvalidationReason::ComptimeMustReevaluate {
                    reasons: reasons.clone(),
                });
            }
            ComptimeReuseVerdict::ClosureInvalidation { reasons } => {
                miss_reasons.push(CombinedMissReason::ComptimeClosureInvalidation {
                    reasons: reasons.clone(),
                });
            }
        }
    }

    if let Some(verdict) = inputs.downstream_fold {
        match verdict {
            DownstreamFoldVerdict::SkipPermitted { .. } => {
                admitted.insert(CombinedReuseClass::ComptimeDownstreamFold);
            }
            DownstreamFoldVerdict::MustInvalidate { reason } => {
                invalidations.insert(CombinedInvalidationReason::ComptimeDownstreamFoldChanged {
                    reason: reason.clone(),
                });
            }
        }
    }

    if let Some(verdict) = inputs.template {
        match verdict {
            TemplateReuseVerdict::Reusable => {
                admitted.insert(CombinedReuseClass::TemplateAndDefaults);
            }
            TemplateReuseVerdict::Invalidated { reasons } => {
                invalidations.insert(CombinedInvalidationReason::TemplateInvalidated {
                    reasons: reasons.clone(),
                });
            }
            TemplateReuseVerdict::ConservativeMiss { reasons } => {
                miss_reasons.push(CombinedMissReason::TemplateConservativeMiss {
                    reasons: reasons.clone(),
                });
            }
        }
    }

    if let Some(verdict) = inputs.device_demand {
        match verdict {
            DeviceDemandReuseVerdict::Incremental => {
                admitted.insert(CombinedReuseClass::DeviceDemand);
            }
            DeviceDemandReuseVerdict::FullFallback { reasons } => {
                miss_reasons.push(CombinedMissReason::DeviceDemandFullFallback {
                    reasons: reasons.clone(),
                });
            }
        }
    }

    match (inputs.warning_bearing, inputs.diagnostic_replay) {
        (_, Some(DiagnosticReplayEligibility::Eligible { .. })) => {
            admitted.insert(CombinedReuseClass::DiagnosticReplay);
            warning_bearing_replay = inputs.warning_bearing;
        }
        (_, Some(DiagnosticReplayEligibility::Miss(reasons))) => {
            miss_reasons.push(CombinedMissReason::DiagnosticReplayMiss {
                reasons: reasons.clone(),
            });
        }
        (true, None) => {
            miss_reasons.push(CombinedMissReason::WarningBearingWithoutReplay);
        }
        (false, None) => {}
    }

    if !miss_reasons.is_empty() {
        return CombinedDecision::ConservativeMiss {
            reasons: miss_reasons,
        };
    }

    if !invalidations.is_empty() {
        return CombinedDecision::Invalidate {
            reasons: invalidations.into_iter().collect(),
        };
    }

    if admitted.is_empty() {
        return CombinedDecision::ConservativeMiss {
            reasons: vec![CombinedMissReason::NoPositiveReuseEvidence],
        };
    }

    CombinedDecision::Reuse {
        admitted_classes: admitted.into_iter().collect(),
        warning_bearing_replay,
    }
}

#[cfg(test)]
#[path = "combined_invalidation_test.rs"]
mod combined_invalidation_test;
