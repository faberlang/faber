//! Default-on v2 IR cache exact-hit driver for reduced HIR-only Wasm package routes.
//!
//! Integrates the existing verified cache primitives (`ir_cache::package_record`,
//! `ir_cache::exact_hit`, `ir_cache::maintenance`, and `commands::ir_cache_transport`)
//! into the external emitter CLI pipeline (`faber build` / `faber emit`):
//!
//! - **Default-on & bypass:** Enabled by default on eligible routes and bypassed for both
//!   reads and writes when `--no-ir-cache` selects [`CacheControlMode::Bypass`].
//! - **Pre-preflight exact hit:** Runs after plugin discovery, capability/schema
//!   negotiation, and initial output collision checks, and before `preflight_external_input`.
//!   A verified hit stages a private [`PinnedTransportView`] (keeping the generation
//!   pinned until plugin exit) and skips both preflight analysis and package reanalysis /
//!   HIR encoding while still invoking the plugin normally.
//! - **Fail-closed safety:** Any missing, ineligible, mismatched, corrupt, drifted, or
//!   degraded cache state drops the reader pin immediately, records a miss reason in
//!   `phase_counts`, and falls back to the ordinary cold path. Output collisions against
//!   cached module or library interface paths are returned directly without invoking the
//!   plugin.
//! - **Fail-open publication:** After a cold eligible build/emit completes with
//!   exit status 0, zero errors, zero warnings, valid admission facts, and no mid-build
//!   drift, the prepared module documents are published atomically. Read-only storage,
//!   budget exhaustion, or other cache I/O failures never fail a valid build.

#[cfg(feature = "hir-fhir")]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use radix::program::discovery::PackageSpec;
#[cfg(feature = "hir-fhir")]
use radix::program::ir_cache::{
    ArtifactTier, BlobVerifyOutcome, CacheOpOutcome, CombinedDecision, CombinedInputs,
    CombinedMissReason, CommandMode, ComptimeReuseVerdict, ComptimeUnknownReadReason,
    DemandFallbackReason, DeviceDemandInvalidationPlan, DeviceDemandPolicyProfile,
    DeviceDemandReuseVerdict, DeviceDemandSnapshot, DiagnosticCapPolicy, DiagnosticPolicyScopeMode,
    DiagnosticReplayEligibility, DiagnosticReplayOutcome, DiagnosticReplayPolicy,
    DiagnosticReplayRecord, DiagnosticReplayRequest, DiagnosticStage, EffectivePolicyFingerprint,
    ExactHitVerdict, FrontendSkipBaseline, FrontendSkipLibraryFacts, FrontendSkipModuleEvidence,
    GenerationStore, HirInitMode, InputCaptureContext, LogicalModuleId, ManagedCache,
    ModeAndLintPolicy, ModuleDiagnosticState, NegotiatedCapabilities,
    POLICY_FINGERPRINT_SCHEMA_VERSION, PackageLinkKind, PackageLinkRecord, PackageRouteKind,
    PackageTemplateDeps, PayloadDigest, PayloadEncoding, PersistedProviderBinding,
    PreflightAdmissionFacts, ProducerIdentity, ProviderCarriageMode, ProviderFailureState,
    PublishPackageResult, ReaderPackFingerprint, RecordedDeprecationState, RecordedDirectiveLevel,
    RecordedScopedPolicy, ReplayedDiagnosticFact, SourcePolicyInputs, StorageBudget,
    StoreFaultPolicy, TargetPolicyInputs, TemplateMissReason, TemplateReuseVerdict,
    TierLoweringPolicy, TierPolicy, TierProfile, TierSchemaSpec, TransportReuseEvidence,
    TransportReuseKey, TransportReuseVerdict, ValidatedModuleDocument,
    ValidatedPackagePublishInput, WholePackageBuildOutcome, WholePackageReuseRequest,
    capture_device_demand_snapshot_if_applicable, capture_template_deps_from_analyzed_program,
    collect_garbage, compute_own_unit_wire_digest, compute_retained_provider_closure_digest,
    evaluate_combined_eligibility, evaluate_exact_hit, evaluate_module_transport_reuse,
    extract_all_module_demand_summaries_for_package, load_device_demand_record,
    load_diagnostic_replay_record, load_template_deps_record, load_validated_package_metadata,
    measure_store_bytes_if_exists, plan_device_demand_invalidation,
    publish_validated_package_with_all_metadata, read_reusable_module_blob,
    replay_diagnostics_for_hit,
};
use radix::program::ir_cache::{
    CacheControlMode, ImportBindingKind, NormaIdentity, ObservedImport, PackageInputFingerprint,
    PackageInstanceId, STORE_V2_RELATIVE_ROOT, Sha256Hex, V2HeadRoute, WASM_TARGET_NAME,
    scan_library_specifiers_in_bytes,
};
use radix::program::library::LibraryResolver;

#[cfg(feature = "hir-fhir")]
use super::emitter_plugin::{self, Capabilities, Failure, Tier};
#[cfg(feature = "hir-fhir")]
use super::ir_cache_transport::{
    PinnedTransportView, StagedModuleSpec, TransportImportSpec, TransportPackageSpec,
    TransportProviderSpec, stage_pinned_transport_view,
};
#[cfg(feature = "hir-fhir")]
use super::phase_counts;

/// Default package version used when a package has no `faber.toml` manifest.
pub(super) const DEFAULT_PACKAGE_VERSION: &str = "0.1.0";

/// Default Faber source edition used when a package has no `faber.toml` manifest.
pub(super) const DEFAULT_PACKAGE_EDITION: &str = "balbus";

/// Whether request-level CLI flags match the v1 exact-hit route candidate
/// (Wasm whole-package `build` or `emit`, without stdin, `--library`, `--cache`, or `--with-tests`).
pub(super) fn is_v1_route_candidate(
    target: &str,
    package: bool,
    emit_library: bool,
    cache: bool,
    stdin_present: bool,
    with_tests: bool,
) -> bool {
    target == WASM_TARGET_NAME
        && package
        && !emit_library
        && !cache
        && !stdin_present
        && !with_tests
}

/// Whether a plugin capability descriptor requests exclusively the HIR tier.
#[cfg(feature = "hir-fhir")]
pub(super) fn is_hir_only_capabilities(caps: &Capabilities) -> bool {
    !caps.input_tiers.is_empty() && caps.input_tiers.iter().all(|req| req.tier == Tier::Hir)
}

/// Inputs for pre-preflight exact-hit lookup.
#[cfg(feature = "hir-fhir")]
pub(super) struct ExactHitContext<'a> {
    pub(super) input: &'a str,
    pub(super) target: &'a str,
    pub(super) route: PackageRouteKind,
    pub(super) package_mode: bool,
    pub(super) caps: &'a Capabilities,
    pub(super) library_home: Option<&'a Path>,
    pub(super) build_output: Option<&'a Path>,
    pub(super) browser_output: Option<&'a Path>,
}

/// Verified exact whole-package hit with freshly rendered diagnostic replay output (`#600`).
#[cfg(feature = "hir-fhir")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ServedExactHit {
    pub(super) view: PinnedTransportView,
    pub(super) rendered_diagnostics: Vec<String>,
}

/// Outcome of attempting to serve a pre-preflight exact IR cache hit.
#[cfg(feature = "hir-fhir")]
#[allow(dead_code)]
pub(super) enum ExactHitLookup {
    /// Verified generation pinned and staged into an isolated plugin transport view.
    Hit(ServedExactHit),
    /// Cache cannot satisfy this request; pin (if any) has been released.
    Miss { reason: String },
    /// An output path collides with a cached module or library interface path.
    Collision(Failure),
    /// Cached warnings were promoted to errors under the active diagnostic policy.
    DiagnosticFailure(Failure),
}

/// Full input/policy snapshot taken before `prepare_with_options` begins.
#[cfg(feature = "hir-fhir")]
pub(super) struct PrePrepareSnapshot {
    pub(super) pre_input: PackageInputFingerprint,
    pub(super) initial_policy: EffectivePolicyFingerprint,
}

/// Metadata for one prepared module document captured on an eligible cold miss.
#[cfg(feature = "hir-fhir")]
#[derive(Debug, Clone)]
pub(super) struct CapturedModuleDocument {
    pub(super) source: String,
    pub(super) segments: Vec<String>,
    pub(super) document: String,
    pub(super) expected_digest: Option<PayloadDigest>,
    pub(super) providers: Vec<PersistedProviderBinding>,
    pub(super) transport_reuse: Option<TransportReuseEvidence>,
    pub(super) frontend_skip: Option<FrontendSkipModuleEvidence>,
    pub(super) comptime_reads: Option<radix::program::ir_cache::ComptimeReadManifest>,
}

/// Cold-path package facts captured during `prepare_with_options` for post-success publication.
#[cfg(feature = "hir-fhir")]
pub(super) struct PreparedCacheCapture {
    pub(super) spec: PackageSpec,
    pub(super) package_name: String,
    pub(super) package_version: String,
    pub(super) package_kind: Option<String>,
    pub(super) edition: String,
    pub(super) manifest_toml: Option<String>,
    pub(super) entry: Option<String>,
    pub(super) error_count: usize,
    pub(super) warning_count: usize,
    pub(super) hir_validated: bool,
    pub(super) rational_checked: bool,
    pub(super) observed_imports: Vec<ObservedImport>,
    pub(super) modules: Vec<CapturedModuleDocument>,
    pub(super) local_links: Vec<(String, String, String)>,
    pub(super) config: radix::Config,
    pub(super) initial_input: Option<PackageInputFingerprint>,
    pub(super) initial_policy: Option<EffectivePolicyFingerprint>,
    pub(super) frontend_skip_library_facts: Option<FrontendSkipLibraryFacts>,
    pub(super) diagnostic_replay: Option<DiagnosticReplayRecord>,
    pub(super) template_deps: Option<PackageTemplateDeps>,
    pub(super) device_demand: Option<DeviceDemandSnapshot>,
    pub(super) policy_digest: Option<Sha256Hex>,
}

#[cfg(feature = "hir-fhir")]
impl PreparedCacheCapture {
    pub(super) fn empty_placeholder() -> Self {
        Self {
            spec: PackageSpec {
                package_root: PathBuf::new(),
                source_root: PathBuf::new(),
                entry: PathBuf::new(),
                manifest_backed: false,
                explicit_file_input: false,
                entry_import_dir: None,
                templates: BTreeMap::new(),
            },
            package_name: String::new(),
            package_version: String::new(),
            package_kind: None,
            edition: DEFAULT_PACKAGE_EDITION.to_owned(),
            manifest_toml: None,
            entry: None,
            error_count: 0,
            warning_count: 0,
            hir_validated: false,
            rational_checked: false,
            observed_imports: Vec::new(),
            modules: Vec::new(),
            local_links: Vec::new(),
            config: radix::Config::default(),
            initial_input: None,
            initial_policy: None,
            frontend_skip_library_facts: None,
            diagnostic_replay: None,
            template_deps: None,
            device_demand: None,
            policy_digest: None,
        }
    }
}

/// Package-local v2 IR cache root (`<package_root>/target/faber/ir/v2`).
///
/// All live CLI cache routes share this single store root, `blobs/`, `generations/`, two-lock
/// contract (`lifetime.lock` + `commit.lock`), and unified budget accounting, isolated by named
/// per-route heads under `heads/<route>.json`.
pub(super) fn cache_store_root(package_root: &Path) -> PathBuf {
    package_root.join(STORE_V2_RELATIVE_ROOT)
}

/// Map a Wasm package route kind to its named v2 head route (`wasm-build` or `wasm-emit`).
#[cfg(feature = "hir-fhir")]
pub(super) fn v2_head_route_for_package_route(route: PackageRouteKind) -> V2HeadRoute {
    match route {
        PackageRouteKind::Build => V2HeadRoute::wasm_build(),
        PackageRouteKind::Emit => V2HeadRoute::wasm_emit(),
        PackageRouteKind::Other => V2HeadRoute::default_route(),
    }
}

/// Concrete producer build identity derived from `FABER_BUILD_COMMIT`, if embedded and non-empty.
pub(super) fn producer_build_identity() -> Option<String> {
    option_env!("FABER_BUILD_COMMIT")
        .map(str::trim)
        .filter(|sha| !sha.is_empty())
        .map(|sha| format!("git:{sha}"))
}

/// Pinned baseline generation metadata backing per-module transport reuse (`#338`).
#[cfg(feature = "hir-fhir")]
pub(super) struct PinnedTransportReuseBaseline {
    pub(super) pinned: radix::program::ir_cache::PinnedGeneration,
    pub(super) admission_record: radix::program::ir_cache::PersistedPackageAdmissionRecord,
}

#[cfg(feature = "hir-fhir")]
impl PinnedTransportReuseBaseline {
    fn lookup<'a>(
        &'a self,
        source: &str,
    ) -> Option<(
        &'a radix::program::ir_cache::PersistedModuleEntry,
        &'a radix::program::ir_cache::ModuleArtifactRecord,
    )> {
        let entry = self
            .admission_record
            .manifest_metadata
            .modules
            .iter()
            .find(|candidate| candidate.source == source)?;
        let artifact = self.pinned.manifest().artifacts.iter().find(|candidate| {
            candidate.module.source_path == source && candidate.tier == ArtifactTier::Hir
        })?;
        Some((entry, artifact))
    }
}

/// Per-prepare session coordinating per-module transport reuse lookups and evidence capture.
///
/// Even when no baseline generation is available (first cold run), this session still computes
/// [`TransportReuseEvidence`] for every clean module so the published generation can authorize
/// partial reuse on subsequent edits.
#[cfg(feature = "hir-fhir")]
pub(super) struct TransportReuseSession {
    baseline: Option<PinnedTransportReuseBaseline>,
    policy_digest: Sha256Hex,
    encoding: PayloadEncoding,
    hir_schema_version: u32,
    wire_shape_hash: u64,
    host_float_widen: bool,
    init_mode: HirInitMode,
    supports_rational: bool,
    carriage_mode: ProviderCarriageMode,
    expose_module_digests: bool,
    provider_digest_memo: BTreeMap<usize, String>,
    comptime_plan: Option<super::ir_cache_comptime::ComptimeBaselinePlan>,
    device_demand_plan: Option<DeviceDemandInvalidationPlan>,
}

#[cfg(feature = "hir-fhir")]
impl TransportReuseSession {
    /// Open a per-module transport reuse session for a Wasm HIR-only package invocation.
    ///
    /// Returns `None` when the route or capabilities are ineligible for v1 publication/reuse
    /// (for example full carriage or non-HIR tiers). Missing, corrupt, or policy-mismatched
    /// baseline generations fail closed to `baseline: None` while still allowing fresh evidence
    /// capture for eligible cold runs.
    pub(super) fn open(
        input: &str,
        route: PackageRouteKind,
        caps: &Capabilities,
        library_home: Option<&Path>,
    ) -> Option<Self> {
        if !is_v1_route_candidate(WASM_TARGET_NAME, true, false, false, false, false)
            || !caps.package_omit_local_providers
            || !is_hir_only_capabilities(caps)
        {
            return None;
        }
        let input_path = faber_cli::package::absolutize_path(Path::new(input));
        let spec = faber_cli::package::discover_package(&input_path).ok()?;
        let (package_id, _name, _kind, edition) = package_identity(&spec).ok()?;
        let config = build_analysis_config(&input_path, library_home);
        let live_policy = build_effective_policy(route, &edition, caps, &config).ok()?;
        let policy_digest = live_policy.compute_digest().ok()?;
        let encoding = if caps.package_compact_hir {
            PayloadEncoding::CompactText
        } else {
            PayloadEncoding::Text
        };
        let hir_schema_version = caps
            .input_tiers
            .iter()
            .find(|req| req.tier == Tier::Hir)
            .map_or(0, |req| req.schema_version);
        if hir_schema_version == 0 || hir_schema_version != radix_hir_fhir::SCHEMA_VERSION {
            return None;
        }

        let baseline = open_baseline_metadata(
            &spec.package_root,
            &package_id,
            route,
            &policy_digest,
            caps.supports_rational,
            false,
        );
        Some(Self {
            baseline,
            policy_digest,
            encoding,
            hir_schema_version,
            wire_shape_hash: radix_hir_fhir::wire_shape_hash(),
            host_float_widen: caps.host_float_widen,
            init_mode: HirInitMode::Eager,
            supports_rational: caps.supports_rational,
            carriage_mode: ProviderCarriageMode::OmitCarried,
            expose_module_digests: caps.package_module_digests,
            provider_digest_memo: BTreeMap::new(),
            comptime_plan: None,
            device_demand_plan: None,
        })
    }

    /// Whether negotiated capabilities opted into exposing `module_digest` in `package.json`.
    #[must_use]
    pub(super) const fn expose_module_digests(&self) -> bool {
        self.expose_module_digests
    }

    /// Construct a transport reuse session with an explicit baseline and parameters (used by `faber check`).
    pub(super) fn new_with_baseline(
        baseline: Option<PinnedTransportReuseBaseline>,
        policy_digest: Sha256Hex,
        encoding: PayloadEncoding,
        hir_schema_version: u32,
        host_float_widen: bool,
        supports_rational: bool,
    ) -> Self {
        Self {
            baseline,
            policy_digest,
            encoding,
            hir_schema_version,
            wire_shape_hash: radix_hir_fhir::wire_shape_hash(),
            host_float_widen,
            init_mode: HirInitMode::Eager,
            supports_rational,
            carriage_mode: ProviderCarriageMode::OmitCarried,
            expose_module_digests: false,
            provider_digest_memo: BTreeMap::new(),
            comptime_plan: None,
            device_demand_plan: None,
        }
    }

    /// Evaluate and attach a G3 [`DeviceDemandInvalidationPlan`] when either the pinned baseline
    /// carries a persisted `device_demand_digest` or the live analysis contains device constructs.
    pub(super) fn attach_device_demand_plan_if_relevant(
        &mut self,
        config: &radix::Config,
        program: &radix::program::analyze::AnalyzedProgram,
        live_snapshot: Option<&DeviceDemandSnapshot>,
    ) {
        let Some(baseline) = &self.baseline else {
            return;
        };
        let has_baseline_demand = baseline.admission_record.device_demand_digest.is_some();
        if !has_baseline_demand && live_snapshot.is_none() {
            return;
        }
        let live_policy = DeviceDemandPolicyProfile::from_config(config);
        let base_snapshot =
            match load_device_demand_record(&baseline.pinned, &baseline.admission_record) {
                Ok(snap) => snap,
                Err(err) => {
                    let reason = DemandFallbackReason::UnsupportedEvidence {
                        detail: err.to_string(),
                    };
                    self.device_demand_plan = Some(plan_device_demand_invalidation(
                        None,
                        &live_policy,
                        &BTreeMap::new(),
                        &[reason],
                    ));
                    return;
                }
            };
        let summaries = match extract_all_module_demand_summaries_for_package(
            &baseline.admission_record.exact_key.package,
            program,
        ) {
            Ok(summaries) => summaries,
            Err(detail) => {
                let reason = DemandFallbackReason::UnsupportedEvidence { detail };
                self.device_demand_plan = Some(plan_device_demand_invalidation(
                    base_snapshot.as_ref(),
                    &live_policy,
                    &BTreeMap::new(),
                    &[reason],
                ));
                return;
            }
        };
        let plan =
            plan_device_demand_invalidation(base_snapshot.as_ref(), &live_policy, &summaries, &[]);
        self.device_demand_plan = Some(plan);
    }

    /// Evaluate and attach a G1 [`super::ir_cache_comptime::ComptimeBaselinePlan`] when either
    /// the pinned baseline or the live analysis carries any linked compile-time read manifest.
    pub(super) fn attach_comptime_plan_if_relevant(
        &mut self,
        config: &radix::Config,
        program: &radix::program::analyze::AnalyzedProgram,
        live_manifests: &BTreeMap<String, radix::program::ir_cache::ComptimeReadManifest>,
        relative_source: impl Fn(&Path) -> Option<String>,
    ) {
        let Some(baseline) = &self.baseline else {
            return;
        };
        if !super::ir_cache_comptime::ComptimeBaselinePlan::is_relevant(
            &baseline.admission_record.manifest_metadata.modules,
            live_manifests,
        ) {
            return;
        }
        let live_input =
            faber_cli::package::library_resolver_for_package(config, &program.spec.package_root)
                .ok()
                .and_then(|resolver| {
                    let norma_identity = resolve_norma_identity(&resolver).ok()?;
                    let observed_imports = observed_imports_from_fingerprint(
                        &program.spec.package_root,
                        &baseline.admission_record.input_fingerprint,
                    );
                    let capture_ctx = InputCaptureContext {
                        package: &baseline.admission_record.exact_key.package,
                        spec: &program.spec,
                        library_resolver: &resolver,
                        include_proba: false,
                        norma_identity,
                        extra_package_files: &[],
                        parsed_files: &[],
                        observed_imports: &observed_imports,
                    };
                    PackageInputFingerprint::capture(&capture_ctx).ok()
                });
        let plan = super::ir_cache_comptime::ComptimeBaselinePlan::evaluate(
            &baseline.admission_record,
            live_input.as_ref(),
            program,
            live_manifests,
            relative_source,
        );
        self.comptime_plan = Some(plan);
    }

    /// Whether attempting per-module L2 transport reuse before encoding can pay off for this
    /// package.
    ///
    /// Returns `false` when no baseline generation is pinned or when the package has at most one
    /// module (where an exact-hit miss already showed the sole module cannot match unmodified).
    #[must_use]
    pub(super) const fn can_attempt_reuse_for_package(&self, module_count: usize) -> bool {
        self.baseline.is_some() && module_count > 1
    }

    /// Build [`TransportReuseEvidence`] directly from pre-widening wire digests computed while
    /// preparing the module's single [`radix::module::hir::HirArtifact`].
    pub(super) fn build_module_evidence_from_wire_digests(
        &self,
        source_path: &str,
        omitted_providers: &BTreeSet<String>,
        local_edges: BTreeMap<String, String>,
        external_providers: Vec<PersistedProviderBinding>,
        own_unit_hex: &str,
        retained_provider_closure_hex: &str,
    ) -> Option<TransportReuseEvidence> {
        let relative_path = portable_relative_path(source_path);
        let own_unit_digest =
            Sha256Hex::parse("transport_reuse.own_unit_digest", own_unit_hex).ok()?;
        let retained_provider_closure_digest = Sha256Hex::parse(
            "transport_reuse.retained_provider_closure_digest",
            retained_provider_closure_hex,
        )
        .ok()?;
        let key = TransportReuseKey {
            schema_version: radix::program::ir_cache::TRANSPORT_REUSE_SCHEMA_VERSION,
            encoding: self.encoding,
            tier: ArtifactTier::Hir,
            hir_schema_version: self.hir_schema_version,
            wire_shape_hash: self.wire_shape_hash,
            host_float_widen: self.host_float_widen,
            init_mode: self.init_mode,
            supports_rational: self.supports_rational,
            policy_digest: self.policy_digest.clone(),
            carriage_mode: self.carriage_mode,
            omitted_providers: omitted_providers.clone(),
            source_path: source_path.to_owned(),
            relative_path,
            local_edges,
            external_providers,
            own_unit_digest,
            retained_provider_closure_digest,
        };
        TransportReuseEvidence::build(key).ok()
    }

    /// Compute complete [`TransportReuseEvidence`] for one freshly analyzed module.
    pub(super) fn compute_module_evidence(
        &mut self,
        source_path: &str,
        unit: &radix::module::driver::AnalyzedModule,
        omitted_providers: &BTreeSet<String>,
        local_edges: BTreeMap<String, String>,
        external_providers: Vec<PersistedProviderBinding>,
    ) -> Option<TransportReuseEvidence> {
        let relative_path = portable_relative_path(source_path);
        let own_unit_digest = compute_own_unit_wire_digest(unit, "", &relative_path).ok()?;
        let omitted_opt = match self.carriage_mode {
            ProviderCarriageMode::OmitCarried => Some(omitted_providers),
            ProviderCarriageMode::IncludeCarried | ProviderCarriageMode::NotApplicable => None,
        };
        let retained_provider_closure_digest = compute_retained_provider_closure_digest(
            &unit.provider_units,
            omitted_opt,
            &mut self.provider_digest_memo,
        )
        .ok()?;
        let key = TransportReuseKey {
            schema_version: radix::program::ir_cache::TRANSPORT_REUSE_SCHEMA_VERSION,
            encoding: self.encoding,
            tier: ArtifactTier::Hir,
            hir_schema_version: self.hir_schema_version,
            wire_shape_hash: self.wire_shape_hash,
            host_float_widen: self.host_float_widen,
            init_mode: self.init_mode,
            supports_rational: self.supports_rational,
            policy_digest: self.policy_digest.clone(),
            carriage_mode: self.carriage_mode,
            omitted_providers: omitted_providers.clone(),
            source_path: source_path.to_owned(),
            relative_path,
            local_edges,
            external_providers,
            own_unit_digest,
            retained_provider_closure_digest,
        };
        TransportReuseEvidence::build(key).ok()
    }

    /// Attempt to reuse verified cached `.fab` bytes for one module (strictly fail-closed).
    pub(super) fn try_reuse_module(
        &self,
        warning_free: bool,
        source_path: &str,
        evidence: &TransportReuseEvidence,
    ) -> Option<Vec<u8>> {
        if !warning_free {
            return None;
        }
        if let Some(plan) = &self.comptime_plan
            && !plan.can_reuse_module(source_path)
        {
            return None;
        }
        if let Some(plan) = &self.device_demand_plan {
            if !plan.verdict.is_incremental() {
                return None;
            }
            if plan
                .invalidated_providers
                .iter()
                .chain(plan.affected_rewrite_callers.iter())
                .any(|module| module.source_path == source_path)
            {
                return None;
            }
        }
        let baseline = self.baseline.as_ref()?;
        if !self.supports_rational
            && (!baseline.admission_record.admission.rational_checked
                || baseline.admission_record.admission.rational_supported)
        {
            return None;
        }
        let (entry, artifact) = baseline.lookup(source_path)?;
        match evaluate_module_transport_reuse(warning_free, Some(entry), &evidence.key) {
            TransportReuseVerdict::Hit { digest } => {
                let bytes =
                    read_reusable_module_blob(&baseline.pinned, artifact, source_path).ok()?;
                if bytes.len() as u64 != digest.byte_len {
                    return None;
                }
                Some(bytes)
            }
            TransportReuseVerdict::Miss { .. } => None,
        }
    }
}

#[cfg(feature = "hir-fhir")]
fn open_baseline_metadata(
    package_root: &Path,
    package_id: &PackageInstanceId,
    route: PackageRouteKind,
    policy_digest: &Sha256Hex,
    supports_rational: bool,
    allow_warning_bearing: bool,
) -> Option<PinnedTransportReuseBaseline> {
    open_baseline_metadata_at(
        &cache_store_root(package_root),
        package_id,
        route,
        policy_digest,
        supports_rational,
        allow_warning_bearing,
    )
}

#[cfg(feature = "hir-fhir")]
pub(super) fn open_baseline_metadata_at(
    store_root: &Path,
    package_id: &PackageInstanceId,
    route: PackageRouteKind,
    policy_digest: &Sha256Hex,
    supports_rational: bool,
    allow_warning_bearing: bool,
) -> Option<PinnedTransportReuseBaseline> {
    open_baseline_metadata_for_route(
        store_root,
        v2_head_route_for_package_route(route),
        package_id,
        route,
        policy_digest,
        supports_rational,
        allow_warning_bearing,
    )
}

#[cfg(feature = "hir-fhir")]
pub(super) fn open_baseline_metadata_for_route(
    store_root: &Path,
    head_route: V2HeadRoute,
    package_id: &PackageInstanceId,
    route: PackageRouteKind,
    policy_digest: &Sha256Hex,
    supports_rational: bool,
    allow_warning_bearing: bool,
) -> Option<PinnedTransportReuseBaseline> {
    let store = GenerationStore::for_v2_route(store_root.to_path_buf(), head_route);
    let managed = ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        faber_cli::package::ir_cache_control::resolve_storage_budget_from_env(),
        StoreFaultPolicy::FailOpen,
    );
    let pinned = match managed.open_pinned_generation() {
        Ok(CacheOpOutcome::Completed(Some(pinned))) => pinned,
        Ok(CacheOpOutcome::Completed(None) | CacheOpOutcome::Degraded(_)) | Err(_) => {
            return None;
        }
    };
    let metadata = match load_validated_package_metadata(&pinned) {
        Ok(metadata) => metadata,
        Err(_) => {
            drop(pinned);
            return None;
        }
    };
    let record = &metadata.admission_record;
    let warning_ok = if allow_warning_bearing {
        (record.admission.warning_free && record.admission.warning_count == 0)
            || record.diagnostic_replay_digest.is_some()
    } else {
        record.admission.warning_free && record.admission.warning_count == 0
    };
    if record.exact_key.package != *package_id
        || record.manifest_metadata.target != WASM_TARGET_NAME
        || record.manifest_metadata.route != route
        || record.policy.digest != *policy_digest
        || record.exact_key.capabilities.supports_rational != supports_rational
        || !warning_ok
        || record.admission.error_count > 0
        || !record.admission.hir_validated
    {
        drop(pinned);
        return None;
    }
    Some(PinnedTransportReuseBaseline {
        pinned,
        admission_record: metadata.admission_record,
    })
}

#[cfg(feature = "hir-fhir")]
fn portable_relative_path(name: &str) -> String {
    if name == "-" || name == "<stdin>" {
        return "<stdin>".to_owned();
    }
    Path::new(name)
        .file_name()
        .and_then(|file| file.to_str())
        .unwrap_or(name)
        .to_owned()
}

/// L1 emitted-output lookup request bound to the emitter binary digest and target options (`#606`).
#[cfg(feature = "hir-fhir")]
pub(super) struct OutputCacheLookup<'a> {
    pub(super) emitter_sha256: &'a Sha256Hex,
    pub(super) options: &'a super::ir_cache_output::OutputTargetOptions,
}

/// Outcome of attempting to serve a pre-preflight L1 emitted-output hit or L2 IR transport hit.
#[cfg(feature = "hir-fhir")]
pub(super) enum ExactHitOrOutput {
    /// Verified emitted artifact bundle ready to materialize without launching the plugin (`#606`).
    OutputHit {
        verified: super::ir_cache_output::VerifiedEmittedOutput,
        rendered_diagnostics: Vec<String>,
    },
    /// L2 IR exact hit staged into an isolated plugin transport view (output cache missed).
    TransportHit {
        view: PinnedTransportView,
        exact_key: radix::program::ir_cache::ExactPackageKey,
        package_root: PathBuf,
        rendered_diagnostics: Vec<String>,
    },
    /// Cache cannot satisfy this request; pin (if any) has been released.
    Miss { reason: String },
    /// An output path collides with a cached module or library interface path.
    Collision(Failure),
    /// Cached warnings were promoted to errors under the active diagnostic policy.
    DiagnosticFailure(Failure),
}

#[cfg(feature = "hir-fhir")]
enum ExactHitCandidate {
    Ready {
        spec: PackageSpec,
        pinned: radix::program::ir_cache::PinnedGeneration,
        metadata: radix::program::ir_cache::LoadedPackageMetadata,
        exact_key: radix::program::ir_cache::ExactPackageKey,
        rendered_diagnostics: Vec<String>,
    },
    Miss {
        reason: String,
    },
    Collision(Failure),
    DiagnosticFailure(Failure),
}

/// Capture a complete, locale-independent [`DiagnosticReplayRecord`] from a completed,
/// error-free cold package analysis (`#348`, `#600`).
///
/// Returns `None` when the package is warning-free, carries any error or unpreserved fix, uses
/// a policy/scope that may have suppressed diagnostics, or cannot attribute every diagnostic to
/// a readable UTF-8 package module source buffer.
#[cfg(feature = "hir-fhir")]
pub(super) fn capture_diagnostic_replay_record(
    package: &radix::program::analyze::AnalyzedProgram,
    config: &radix::Config,
    relative_source: impl Fn(&Path) -> Result<String, Failure>,
) -> Option<DiagnosticReplayRecord> {
    capture_diagnostic_replay_record_for_diagnostics(
        package,
        &package.diagnostics,
        config,
        relative_source,
    )
}

/// Variant of [`capture_diagnostic_replay_record`] accepting an already-postprocessed diagnostic
/// slice so callers that keep `package` immutable (such as `faber test`) avoid cloning the
/// analyzed program while matching `producer_policy.resolve_severity`.
#[cfg(feature = "hir-fhir")]
pub(super) fn capture_diagnostic_replay_record_for_diagnostics(
    package: &radix::program::analyze::AnalyzedProgram,
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    config: &radix::Config,
    relative_source: impl Fn(&Path) -> Result<String, Failure>,
) -> Option<DiagnosticReplayRecord> {
    if diagnostics.is_empty() {
        return None;
    }
    if diagnostics
        .iter()
        .any(|diag| diag.is_error() || !diag.fixes.is_empty())
    {
        return None;
    }
    let producer_policy = DiagnosticReplayPolicy::from_config(config);
    if producer_policy.may_suppress() {
        return None;
    }

    let mut modules = BTreeMap::new();
    let mut sources_by_rel = BTreeMap::new();
    let mut path_to_rel = BTreeMap::new();
    for node in package.nodes.values() {
        let rel = relative_source(&node.path).ok()?;
        let source_text = std::fs::read_to_string(&node.path).ok()?;
        let scoped_policies: Vec<RecordedScopedPolicy> = node
            .analysis
            .scoped_policies
            .iter()
            .map(RecordedScopedPolicy::from_semantic)
            .collect();
        if scoped_policies
            .iter()
            .any(|scope| scope.level == RecordedDirectiveLevel::Allow)
        {
            return None;
        }
        let has_deprecated_decls = source_text.contains("@ faber deprecated");
        let deprecation = RecordedDeprecationState::build(
            &producer_policy.edition,
            Vec::new(),
            has_deprecated_decls,
        );
        let source_sha256 = Sha256Hex::of_bytes(source_text.as_bytes());
        let body_byte_offset = radix::module::driver::peel_raw_source(&rel, &source_text)
            .ok()?
            .body_byte_offset;
        path_to_rel.insert(
            node.path.display().to_string(),
            (rel.clone(), body_byte_offset),
        );
        path_to_rel.insert(
            faber_cli::package::absolutize_path(&node.path)
                .display()
                .to_string(),
            (rel.clone(), body_byte_offset),
        );
        sources_by_rel.insert(rel.clone(), source_text);
        modules.insert(
            rel.clone(),
            ModuleDiagnosticState {
                source_path: rel,
                source_sha256,
                scoped_policies,
                deprecation,
            },
        );
    }

    let mut facts = Vec::with_capacity(diagnostics.len());
    for (idx, diag) in diagnostics.iter().enumerate() {
        let (rel_path, body_byte_offset) = path_to_rel
            .get(&diag.file)
            .or_else(|| {
                let abs = faber_cli::package::absolutize_path(Path::new(&diag.file));
                path_to_rel.get(&abs.display().to_string())
            })
            .cloned()?;
        let source_text = sources_by_rel.get(&rel_path).map(String::as_str)?;
        // Compiler diagnostics carry body-relative byte spans (after frontmatter peeling) while
        // `diag.line` is already adjusted to physical 1-based file coordinates. Lift body-relative
        // spans to raw-file byte coordinates so replay verifies and renders against exact raw
        // source bytes (failing closed if neither matches `diag.line`).
        let mut raw_diag = diag.clone();
        if let Some(span) = diag.span {
            let lifted = span
                .start
                .checked_add(body_byte_offset)
                .zip(span.end.checked_add(body_byte_offset))
                .map(|(start, end)| radix::module::diagnostics::Span::new(start, end));
            let matches_line = |candidate: radix::module::diagnostics::Span| -> bool {
                let end = usize::try_from(candidate.end).unwrap_or(usize::MAX);
                let start = usize::try_from(candidate.start).unwrap_or(usize::MAX);
                if end > source_text.len()
                    || !source_text.is_char_boundary(start)
                    || !source_text.is_char_boundary(end)
                {
                    return false;
                }
                let (actual_line, _) =
                    radix::program::ir_cache::compute_line_col_1based(source_text, candidate.start);
                diag.line.is_none_or(|expected| expected == actual_line)
            };
            if let Some(raw_span) = lifted
                && body_byte_offset > 0
                && matches_line(raw_span)
            {
                raw_diag.span = Some(raw_span);
            } else if !matches_line(span) {
                return None;
            }
        }
        let baseline_severity = if raw_diag.diagnostic_id()
            == Some(radix::module::diagnostics::DiagnosticId::DeprecatedApiUse)
        {
            radix::module::diagnostics::DiagnosticId::DeprecatedApiUse.severity()
        } else {
            raw_diag.severity
        };
        let fact = ReplayedDiagnosticFact::from_diagnostic(
            u32::try_from(idx).ok()?,
            DiagnosticStage::from_phase(raw_diag.phase),
            &raw_diag,
            baseline_severity,
            Some(rel_path),
            Some(source_text),
        );
        let reconstructed = fact
            .reconstruct_diagnostic(baseline_severity, Some(source_text))
            .ok()?;
        if raw_diag.diagnostic_id()
            != Some(radix::module::diagnostics::DiagnosticId::DeprecatedApiUse)
        {
            let resolved_severity = producer_policy
                .to_driver_policy()
                .ok()?
                .resolve_severity(&reconstructed);
            if resolved_severity != Some(raw_diag.severity) {
                return None;
            }
        }
        facts.push(fact);
    }

    let record = DiagnosticReplayRecord::build(
        producer_policy,
        DiagnosticPolicyScopeMode::DeprecatedOnlyWithScopes,
        true,
        0,
        modules,
        ProviderFailureState::clean(),
        facts,
    )
    .ok()?;
    if !record.is_warning_bearing() || record.error_count() > 0 {
        return None;
    }
    Some(record)
}

/// Rendered replay outcome produced by verifying a persisted [`DiagnosticReplayRecord`].
#[cfg(feature = "hir-fhir")]
pub(super) struct ReplayedDiagnosticsBundle {
    pub(super) rendered_plain: Vec<String>,
    pub(super) has_errors: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) error_count: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) warning_count: usize,
}

/// Reconstruct raw [`radix::module::diagnostics::Diagnostic`] values from a pinned generation's
/// verified [`DiagnosticReplayRecord`], returning `(diagnostics, has_errors)`.
#[cfg(feature = "hir-fhir")]
pub(super) fn replay_diagnostic_list_from_pinned(
    pinned: &radix::program::ir_cache::PinnedGeneration,
    admission_record: &radix::program::ir_cache::PersistedPackageAdmissionRecord,
    package_root: &Path,
    config: &radix::Config,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    require_fix_preservation: bool,
) -> Result<Option<(Vec<radix::module::diagnostics::Diagnostic>, bool)>, String> {
    let record = match load_diagnostic_replay_record(pinned, admission_record) {
        Ok(Some(record)) => record,
        Ok(None) => {
            if !admission_record.admission.warning_free
                || admission_record.admission.warning_count > 0
            {
                return Err(
                    "warning-bearing cached generation is missing its diagnostic replay record"
                        .to_owned(),
                );
            }
            return Ok(None);
        }
        Err(reason) => return Err(reason.to_string()),
    };
    let mut live_sources = BTreeMap::new();
    for source_path in record.modules.keys() {
        let full_path = package_root.join(source_path);
        let text = std::fs::read_to_string(&full_path)
            .map_err(|err| format!("cannot read `{source_path}` for diagnostic replay: {err}"))?;
        live_sources.insert(source_path.clone(), text);
    }
    let live_policy = DiagnosticReplayPolicy::from_config(config);
    let clean_failures = ProviderFailureState::clean();
    let request = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &live_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation,
    };
    match replay_diagnostics_for_hit(&record, &request, locale_pack) {
        DiagnosticReplayOutcome::Hit(hit) => Ok(Some((hit.diagnostics, hit.has_errors))),
        DiagnosticReplayOutcome::Miss(reasons) => {
            let reason = reasons.first().map_or_else(
                || "diagnostic replay mismatch".to_owned(),
                ToString::to_string,
            );
            Err(reason)
        }
    }
}

#[cfg(feature = "hir-fhir")]
fn replay_diagnostics_from_pinned(
    pinned: &radix::program::ir_cache::PinnedGeneration,
    admission_record: &radix::program::ir_cache::PersistedPackageAdmissionRecord,
    package_root: &Path,
    config: &radix::Config,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    require_fix_preservation: bool,
) -> Result<Option<ReplayedDiagnosticsBundle>, String> {
    let record = match load_diagnostic_replay_record(pinned, admission_record) {
        Ok(Some(record)) => record,
        Ok(None) => {
            if !admission_record.admission.warning_free
                || admission_record.admission.warning_count > 0
            {
                return Err(
                    "warning-bearing cached generation is missing its diagnostic replay record"
                        .to_owned(),
                );
            }
            return Ok(None);
        }
        Err(reason) => return Err(reason.to_string()),
    };
    let mut live_sources = BTreeMap::new();
    for source_path in record.modules.keys() {
        let full_path = package_root.join(source_path);
        let text = std::fs::read_to_string(&full_path)
            .map_err(|err| format!("cannot read `{source_path}` for diagnostic replay: {err}"))?;
        live_sources.insert(source_path.clone(), text);
    }
    let live_policy = DiagnosticReplayPolicy::from_config(config);
    let clean_failures = ProviderFailureState::clean();
    let request = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &live_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation,
    };
    match replay_diagnostics_for_hit(&record, &request, locale_pack) {
        DiagnosticReplayOutcome::Hit(hit) => {
            let rendered_plain = if locale_pack.is_some() {
                hit.rendered.into_iter().map(|r| r.plain).collect()
            } else {
                hit.diagnostics
                    .iter()
                    .map(radix::module::diagnostics::render_plain)
                    .collect()
            };
            Ok(Some(ReplayedDiagnosticsBundle {
                rendered_plain,
                has_errors: hit.has_errors,
                error_count: hit.error_count,
                warning_count: hit.warning_count,
            }))
        }
        DiagnosticReplayOutcome::Miss(reasons) => {
            let reason = reasons.first().map_or_else(
                || "diagnostic replay mismatch".to_owned(),
                ToString::to_string,
            );
            Err(reason)
        }
    }
}

/// Evaluate diagnostic replay for the current head generation of `package_root` under a caller-
/// supplied `config` and diagnostics `locale_pack` (`#348`, `#600`).
///
/// Allows testing `--deny-warnings` promotion and `en`/`la` locale re-rendering directly against
/// persisted warning-bearing cache state while failing closed on any missing or invalid record.
#[cfg(all(test, feature = "hir-fhir"))]
pub(super) fn replay_cached_diagnostics_under_policy(
    package_root: &Path,
    config: &radix::Config,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) -> Result<Option<ReplayedDiagnosticsBundle>, String> {
    let store =
        GenerationStore::for_v2_route(cache_store_root(package_root), V2HeadRoute::wasm_build());
    let managed = ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        faber_cli::package::ir_cache_control::resolve_storage_budget_from_env(),
        StoreFaultPolicy::FailOpen,
    );
    let pinned = match managed.open_pinned_generation() {
        Ok(CacheOpOutcome::Completed(Some(pinned))) => pinned,
        Ok(CacheOpOutcome::Completed(None)) => return Err("no cached generation".to_owned()),
        Ok(CacheOpOutcome::Degraded(reason)) => return Err(reason.to_string()),
        Err(error) => return Err(error.to_string()),
    };
    let metadata = load_validated_package_metadata(&pinned).map_err(|err| err.to_string())?;
    let result = replay_diagnostics_from_pinned(
        &pinned,
        &metadata.admission_record,
        package_root,
        config,
        locale_pack,
        true,
    );
    drop(pinned);
    result
}

/// Attempt to serve a verified exact whole-package hit before preflight analysis.
#[cfg(feature = "hir-fhir")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn try_serve_exact_hit(ctx: &ExactHitContext<'_>) -> ExactHitLookup {
    let input_path = faber_cli::package::absolutize_path(Path::new(ctx.input));
    let config = build_analysis_config(&input_path, ctx.library_home);
    try_serve_exact_hit_with_config(ctx, &config, None)
}

/// Attempt to serve a verified exact whole-package hit using an explicit analysis `config` and
/// optional diagnostics [`radix::module::locale::LocalePack`] for fresh warning rendering (`#600`).
#[cfg(feature = "hir-fhir")]
pub(super) fn try_serve_exact_hit_with_config(
    ctx: &ExactHitContext<'_>,
    config: &radix::Config,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) -> ExactHitLookup {
    match evaluate_exact_hit_candidate(ctx, config, locale_pack) {
        ExactHitCandidate::Ready {
            pinned,
            metadata,
            rendered_diagnostics,
            ..
        } => {
            let transport_spec = match build_transport_spec(
                &pinned,
                &metadata.admission_record,
                ctx.caps.package_module_digests,
            ) {
                Ok(spec) => spec,
                Err(reason) => {
                    drop(pinned);
                    return ExactHitLookup::Miss { reason };
                }
            };
            match stage_pinned_transport_view(pinned, &transport_spec) {
                Ok(view) => ExactHitLookup::Hit(ServedExactHit {
                    view,
                    rendered_diagnostics,
                }),
                Err(error) => ExactHitLookup::Miss {
                    reason: error.to_string(),
                },
            }
        }
        ExactHitCandidate::Miss { reason } => ExactHitLookup::Miss { reason },
        ExactHitCandidate::Collision(failure) => ExactHitLookup::Collision(failure),
        ExactHitCandidate::DiagnosticFailure(failure) => ExactHitLookup::DiagnosticFailure(failure),
    }
}

/// Attempt to serve a verified L1 emitted-output hit before staging transport files (`#606`),
/// falling back to a verified L2 IR transport hit or cold miss when absent/corrupt/mismatched.
/// Both `OutputHit` and `TransportHit` carry freshly replayed warning diagnostics (`#600`).
#[cfg(feature = "hir-fhir")]
pub(super) fn try_serve_exact_hit_or_output(
    ctx: &ExactHitContext<'_>,
    output_lookup: Option<&OutputCacheLookup<'_>>,
) -> ExactHitOrOutput {
    let input_path = faber_cli::package::absolutize_path(Path::new(ctx.input));
    let config = build_analysis_config(&input_path, ctx.library_home);
    let (spec, pinned, metadata, exact_key, rendered_diagnostics) =
        match evaluate_exact_hit_candidate(ctx, &config, None) {
            ExactHitCandidate::Ready {
                spec,
                pinned,
                metadata,
                exact_key,
                rendered_diagnostics,
            } => (spec, pinned, metadata, exact_key, rendered_diagnostics),
            ExactHitCandidate::Miss { reason } => return ExactHitOrOutput::Miss { reason },
            ExactHitCandidate::Collision(failure) => return ExactHitOrOutput::Collision(failure),
            ExactHitCandidate::DiagnosticFailure(failure) => {
                return ExactHitOrOutput::DiagnosticFailure(failure);
            }
        };

    if let Some(lookup) = output_lookup
        && let Ok(output_key) = super::ir_cache_output::EmittedOutputKey::compute(
            exact_key.derivation_digest.clone(),
            lookup.emitter_sha256.clone(),
            lookup.options.clone(),
        )
        && let Ok(Some(verified)) = super::ir_cache_output::try_load_verified_output(
            &cache_store_root(&spec.package_root),
            &output_key,
        )
    {
        drop(pinned);
        return ExactHitOrOutput::OutputHit {
            verified,
            rendered_diagnostics,
        };
    }

    let transport_spec = match build_transport_spec(
        &pinned,
        &metadata.admission_record,
        ctx.caps.package_module_digests,
    ) {
        Ok(spec) => spec,
        Err(reason) => {
            drop(pinned);
            return ExactHitOrOutput::Miss { reason };
        }
    };

    match stage_pinned_transport_view(pinned, &transport_spec) {
        Ok(view) => ExactHitOrOutput::TransportHit {
            view,
            exact_key,
            package_root: spec.package_root,
            rendered_diagnostics,
        },
        Err(error) => ExactHitOrOutput::Miss {
            reason: error.to_string(),
        },
    }
}

#[cfg(feature = "hir-fhir")]
fn evaluate_exact_hit_candidate(
    ctx: &ExactHitContext<'_>,
    config: &radix::Config,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) -> ExactHitCandidate {
    if !is_v1_route_candidate(ctx.target, ctx.package_mode, false, false, false, false) {
        return ExactHitCandidate::Miss {
            reason: "unsupported v1 target or route".to_owned(),
        };
    }
    if !ctx.caps.package_omit_local_providers {
        return ExactHitCandidate::Miss {
            reason: "full provider carriage is not eligible for v1 reuse".to_owned(),
        };
    }
    if !is_hir_only_capabilities(ctx.caps) {
        return ExactHitCandidate::Miss {
            reason: "non-HIR or empty requested tier set is not eligible for v1 reuse".to_owned(),
        };
    }

    let input_path = faber_cli::package::absolutize_path(Path::new(ctx.input));
    let spec = match faber_cli::package::discover_package(&input_path) {
        Ok(spec) => spec,
        Err(diagnostic) => {
            return ExactHitCandidate::Miss {
                reason: format!(
                    "package discovery failed: {}",
                    diagnostic.issue().unwrap_or("invalid_package")
                ),
            };
        }
    };

    let (package_id, _pkg_name, _pkg_kind, edition) = match package_identity(&spec) {
        Ok(identity) => identity,
        Err(reason) => return ExactHitCandidate::Miss { reason },
    };

    let resolver =
        match faber_cli::package::library_resolver_for_package(config, &spec.package_root) {
            Ok(resolver) => resolver,
            Err(diags) => {
                return ExactHitCandidate::Miss {
                    reason: format!(
                        "library resolver setup failed ({} diagnostic(s))",
                        diags.len()
                    ),
                };
            }
        };
    let norma_identity = match resolve_norma_identity(&resolver) {
        Ok(identity) => identity,
        Err(reason) => return ExactHitCandidate::Miss { reason },
    };
    let live_policy = match build_effective_policy(ctx.route, &edition, ctx.caps, config) {
        Ok(policy) => policy,
        Err(reason) => return ExactHitCandidate::Miss { reason },
    };
    let reuse_request =
        build_reuse_request(true, ctx.target, ctx.route, ctx.package_mode, ctx.caps);

    let store = GenerationStore::for_v2_route(
        cache_store_root(&spec.package_root),
        v2_head_route_for_package_route(ctx.route),
    );
    let managed = ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        faber_cli::package::ir_cache_control::resolve_storage_budget_from_env(),
        StoreFaultPolicy::FailOpen,
    );
    let pinned = match managed.open_pinned_generation_metadata() {
        Ok(CacheOpOutcome::Completed(Some(pinned))) => pinned,
        Ok(CacheOpOutcome::Completed(None)) => {
            return ExactHitCandidate::Miss {
                reason: "no cached generation".to_owned(),
            };
        }
        Ok(CacheOpOutcome::Degraded(reason)) => {
            return ExactHitCandidate::Miss {
                reason: reason.to_string(),
            };
        }
        Err(error) => {
            return ExactHitCandidate::Miss {
                reason: error.to_string(),
            };
        }
    };

    // PERF: Validate metadata before reading module blobs so misses perform zero full-blob reads
    // and hits read/hash each module blob exactly once while staging.
    let metadata = match load_validated_package_metadata(&pinned) {
        Ok(metadata) => metadata,
        Err(reason) => {
            drop(pinned);
            return ExactHitCandidate::Miss {
                reason: reason.to_string(),
            };
        }
    };

    let observed_imports = observed_imports_from_fingerprint(
        &spec.package_root,
        &metadata.admission_record.input_fingerprint,
    );
    let capture_ctx = InputCaptureContext {
        package: &package_id,
        spec: &spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };

    let exact_key = match evaluate_exact_hit(
        &reuse_request,
        &capture_ctx,
        &live_policy,
        &metadata.admission_record.exact_key,
        &metadata.admission_record.input_fingerprint,
        &metadata.generation_id,
    ) {
        ExactHitVerdict::EligibleForPayloadVerification { key, .. } => key,
        ExactHitVerdict::Miss(reasons) => {
            drop(pinned);
            let reason = reasons
                .first()
                .map_or_else(|| "exact hit mismatch".to_owned(), ToString::to_string);
            return ExactHitCandidate::Miss { reason };
        }
    };

    let (comptime_verdict, comptime_miss) = evaluate_comptime_for_exact_hit(
        &spec.package_root,
        &metadata.admission_record.manifest_metadata.modules,
    );

    let (replay_has_warnings, replay_eligibility, rendered_diagnostics) =
        match replay_diagnostics_from_pinned(
            &pinned,
            &metadata.admission_record,
            &spec.package_root,
            config,
            locale_pack,
            true,
        ) {
            Ok(Some(bundle)) if bundle.has_errors => {
                drop(pinned);
                return ExactHitCandidate::DiagnosticFailure(Failure::new(
                    faber_cli::exit_status::DATA_ERROR,
                    bundle.rendered_plain.join("\n"),
                ));
            }
            Ok(Some(bundle)) => {
                let eligibility = metadata
                    .admission_record
                    .diagnostic_replay_digest
                    .as_ref()
                    .map(|digest| DiagnosticReplayEligibility::Eligible {
                        record_digest: digest.sha256.clone(),
                        diagnostic_count: bundle.warning_count,
                        warning_count: bundle.warning_count,
                        error_count: bundle.error_count,
                        suppressed_count: 0,
                    });
                (bundle.warning_count > 0, eligibility, bundle.rendered_plain)
            }
            Ok(None) => (false, None, Vec::new()),
            Err(reason) => {
                drop(pinned);
                return ExactHitCandidate::Miss { reason };
            }
        };

    let (template_verdict, template_miss) =
        evaluate_template_deps_for_exact_hit(&pinned, &metadata.admission_record);

    let (device_demand_verdict, device_demand_miss) =
        evaluate_device_demand_for_exact_hit(&pinned, &metadata.admission_record, config);

    let exact_hit_gate = evaluate_driver_g5_gate(
        false,
        replay_has_warnings,
        live_policy.untracked_inputs_observed,
        false,
        comptime_verdict.as_ref(),
        template_verdict.as_ref(),
        device_demand_verdict.as_ref(),
        replay_eligibility.as_ref(),
    );
    if !is_gate_clear_for_core_v1(&exact_hit_gate) {
        let reason = comptime_miss
            .or(template_miss)
            .or(device_demand_miss)
            .unwrap_or_else(|| {
                format!("combined eligibility gate refused hit: {exact_hit_gate:?}")
            });
        drop(pinned);
        return ExactHitCandidate::Miss { reason };
    }

    if let Err(failure) = check_cached_output_collisions(
        &spec.package_root,
        &resolver,
        &metadata.admission_record.manifest_metadata.modules,
        &metadata.admission_record.input_fingerprint,
        ctx.build_output,
        ctx.browser_output,
    ) {
        drop(pinned);
        return ExactHitCandidate::Collision(failure);
    }

    ExactHitCandidate::Ready {
        spec,
        pinned,
        metadata,
        exact_key,
        rendered_diagnostics,
    }
}

/// Capture input file digests and effective policy before cold preparation runs.
#[cfg(feature = "hir-fhir")]
pub(super) fn snapshot_pre_prepare(
    input: &str,
    route: PackageRouteKind,
    caps: &Capabilities,
    library_home: Option<&Path>,
) -> Option<PrePrepareSnapshot> {
    if !caps.package_omit_local_providers || !is_hir_only_capabilities(caps) {
        return None;
    }
    let input_path = faber_cli::package::absolutize_path(Path::new(input));
    let spec = faber_cli::package::discover_package(&input_path).ok()?;
    let (package_id, _name, _kind, edition) = package_identity(&spec).ok()?;
    let config = build_analysis_config(&input_path, library_home);
    let resolver =
        faber_cli::package::library_resolver_for_package(&config, &spec.package_root).ok()?;
    let norma_identity = resolve_norma_identity(&resolver).ok()?;
    let initial_policy = build_effective_policy(route, &edition, caps, &config).ok()?;
    let base_ctx = InputCaptureContext {
        package: &package_id,
        spec: &spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: norma_identity.clone(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &[],
    };
    let base_input = PackageInputFingerprint::capture(&base_ctx).ok()?;
    let pre_observed = prescan_library_imports(&spec, &base_input, &resolver).ok()?;
    let pre_input = if pre_observed.is_empty() {
        base_input
    } else {
        let capture_ctx = InputCaptureContext {
            package: &package_id,
            spec: &spec,
            library_resolver: &resolver,
            include_proba: false,
            norma_identity,
            extra_package_files: &[],
            parsed_files: &[],
            observed_imports: &pre_observed,
        };
        PackageInputFingerprint::capture(&capture_ctx).ok()?
    };
    Some(PrePrepareSnapshot {
        pre_input,
        initial_policy,
    })
}

pub(super) fn prescan_library_imports(
    spec: &PackageSpec,
    base_input: &PackageInputFingerprint,
    resolver: &LibraryResolver,
) -> std::io::Result<Vec<ObservedImport>> {
    let mut observed = Vec::new();
    let mut seen_specifiers = BTreeSet::new();
    let mut scan_file = |path: PathBuf| -> std::io::Result<()> {
        let bytes = std::fs::read(&path)?;
        for specifier in scan_library_specifiers_in_bytes(&bytes) {
            if !seen_specifiers.insert(specifier.clone()) {
                continue;
            }
            if matches!(resolver.resolve(&specifier), Ok(Some(_))) {
                observed.push(ObservedImport {
                    from_file: path.clone(),
                    specifier,
                    alias: String::new(),
                    import_kind: ImportBindingKind::Selective,
                });
            }
        }
        Ok(())
    };
    for rel in base_input.source_files.keys() {
        scan_file(spec.package_root.join(rel))?;
    }
    for (name, mount) in &base_input.templates {
        if !mount.exists {
            continue;
        }
        let Some(root) = spec.templates.get(name) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("template mount `{name}` is missing from package spec"),
            ));
        };
        for rel in mount.files.keys() {
            scan_file(root.join(rel))?;
        }
    }
    Ok(observed)
}

#[cfg(feature = "hir-fhir")]
pub(super) fn pre_prepare_inputs_match(
    pre: &PackageInputFingerprint,
    initial: &PackageInputFingerprint,
) -> bool {
    pre.schema_version == initial.schema_version
        && pre.package == initial.package
        && pre.include_proba == initial.include_proba
        && pre.manifest_backed == initial.manifest_backed
        && pre.explicit_file_input == initial.explicit_file_input
        && pre.source_root == initial.source_root
        && pre.entry_path == initial.entry_path
        && pre.source_files == initial.source_files
        && pre.manifest_file == initial.manifest_file
        && pre.lock_file == initial.lock_file
        && pre.package_data_files == initial.package_data_files
        && pre.templates == initial.templates
        && pre.search_roots == initial.search_roots
        && pre.declared_dependencies == initial.declared_dependencies
        && pre.dependency_aliases == initial.dependency_aliases
        && pre.norma_identity == initial.norma_identity
        && initial
            .selected_libraries
            .iter()
            .all(|(provider, post_lib)| {
                pre.selected_libraries
                    .get(provider)
                    .is_none_or(|pre_lib| pre_lib == post_lib)
            })
}

/// Capture the initial complete input fingerprint (with observed imports from analysis) and
/// confirm on-disk inputs did not drift while analysis was running.
#[cfg(feature = "hir-fhir")]
pub(super) fn finalize_initial_snapshot(
    capture: &mut PreparedCacheCapture,
    pre: Option<&PrePrepareSnapshot>,
    route: PackageRouteKind,
    caps: &Capabilities,
) {
    let Some(pre) = pre else {
        return;
    };
    if capture.error_count > 0 || (capture.warning_count > 0 && capture.diagnostic_replay.is_none())
    {
        return;
    }
    let Ok(package_id) = PackageInstanceId::new(
        capture.package_name.as_str(),
        capture.package_version.as_str(),
        "root",
    ) else {
        return;
    };
    let Ok(resolver) = faber_cli::package::library_resolver_for_package(
        &capture.config,
        &capture.spec.package_root,
    ) else {
        return;
    };
    let Ok(norma_identity) = resolve_norma_identity(&resolver) else {
        return;
    };
    let Ok(current_policy) = build_effective_policy(route, &capture.edition, caps, &capture.config)
    else {
        return;
    };
    if current_policy != pre.initial_policy {
        return;
    }
    if let (Some(deps), Ok(policy_digest)) =
        (&capture.template_deps, current_policy.compute_digest())
        && deps
            .policy_digest
            .as_ref()
            .is_some_and(|d| *d != policy_digest)
    {
        capture.template_deps = None;
    }
    let capture_ctx = InputCaptureContext {
        package: &package_id,
        spec: &capture.spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &capture.observed_imports,
    };
    let Ok(initial_input) = PackageInputFingerprint::capture(&capture_ctx) else {
        return;
    };
    if !pre_prepare_inputs_match(&pre.pre_input, &initial_input) {
        return;
    }
    capture.initial_input = Some(initial_input);
    capture.initial_policy = Some(pre.initial_policy.clone());
}

/// Publish a validated cold preparation to the package-local IR cache (fail-open) and return
/// the committed `(ExactPackageKey, package_root)` for optional L1 emitted-output caching (`#606`).
#[cfg(feature = "hir-fhir")]
pub(super) fn publish_after_cold_prepare_with_key(
    transport_dir: &Path,
    route: PackageRouteKind,
    caps: &Capabilities,
    capture: &PreparedCacheCapture,
    cache_mode: CacheControlMode,
) -> Option<(radix::program::ir_cache::ExactPackageKey, PathBuf)> {
    publish_after_cold_prepare_inner(transport_dir, route, caps, capture, cache_mode)
        .ok()
        .map(|(_result, key, root)| (key, root))
}

#[cfg(feature = "hir-fhir")]
#[cfg_attr(not(test), allow(dead_code))]
fn publish_after_cold_prepare_checked(
    transport_dir: &Path,
    route: PackageRouteKind,
    caps: &Capabilities,
    capture: &PreparedCacheCapture,
    cache_mode: CacheControlMode,
) -> Result<PublishPackageResult, String> {
    publish_after_cold_prepare_inner(transport_dir, route, caps, capture, cache_mode)
        .map(|(result, _key, _root)| result)
}

#[cfg(feature = "hir-fhir")]
fn publish_after_cold_prepare_inner(
    transport_dir: &Path,
    route: PackageRouteKind,
    caps: &Capabilities,
    capture: &PreparedCacheCapture,
    cache_mode: CacheControlMode,
) -> Result<
    (
        PublishPackageResult,
        radix::program::ir_cache::ExactPackageKey,
        PathBuf,
    ),
    String,
> {
    if !cache_mode.allows_write() {
        return Err("cache write bypassed".to_owned());
    }
    if capture.error_count > 0 || !capture.hir_validated {
        return Err(format!(
            "ineligible outcome: errors={} warnings={} hir_validated={}",
            capture.error_count, capture.warning_count, capture.hir_validated
        ));
    }
    if capture.warning_count > 0 && capture.diagnostic_replay.is_none() {
        return Err(format!(
            "ineligible outcome: warnings={} without verified diagnostic replay record",
            capture.warning_count
        ));
    }
    let (Some(initial_input), Some(initial_policy)) =
        (&capture.initial_input, &capture.initial_policy)
    else {
        return Err("missing initial input/policy snapshot".to_owned());
    };
    if !caps.package_omit_local_providers || !is_hir_only_capabilities(caps) {
        return Err("capabilities not eligible for v1 publish".to_owned());
    }
    let package_id = PackageInstanceId::new(
        capture.package_name.as_str(),
        capture.package_version.as_str(),
        "root",
    )
    .map_err(|err| err.to_string())?;
    let resolver = faber_cli::package::library_resolver_for_package(
        &capture.config,
        &capture.spec.package_root,
    )
    .map_err(|diags| format!("library resolver failed ({} diag(s))", diags.len()))?;
    let norma_identity = resolve_norma_identity(&resolver)?;
    let current_policy = build_effective_policy(route, &capture.edition, caps, &capture.config)?;
    let replay_eligibility =
        capture
            .diagnostic_replay
            .as_ref()
            .map(|record| DiagnosticReplayEligibility::Eligible {
                record_digest: record.record_digest.clone(),
                diagnostic_count: capture.warning_count,
                warning_count: capture.warning_count,
                error_count: capture.error_count,
                suppressed_count: 0,
            });
    let untracked_comptime = super::ir_cache_comptime::find_incomplete_comptime_read(
        capture
            .modules
            .iter()
            .filter_map(|module| module.comptime_reads.as_ref()),
    );
    let has_any_comptime = capture.modules.iter().any(|m| m.comptime_reads.is_some());
    let comptime_verdict = if let Some(detail) = &untracked_comptime {
        Some(ComptimeReuseVerdict::ClosureInvalidation {
            reasons: vec![ComptimeUnknownReadReason::DynamicOrUntrackedRead {
                module: capture.package_name.clone(),
                detail: detail.clone(),
            }],
        })
    } else if has_any_comptime {
        Some(ComptimeReuseVerdict::Unchanged)
    } else {
        None
    };
    let template_verdict = capture.template_deps.as_ref().map(|deps| {
        deps.first_miss_reason()
            .map_or(TemplateReuseVerdict::Reusable, |reason| {
                TemplateReuseVerdict::ConservativeMiss {
                    reasons: vec![reason.clone()],
                }
            })
    });
    let device_demand_verdict = capture.device_demand.as_ref().map(|snapshot| {
        let live_policy = DeviceDemandPolicyProfile::from_config(&capture.config);
        plan_device_demand_invalidation(Some(snapshot), &live_policy, &BTreeMap::new(), &[]).verdict
    });
    let publish_gate = evaluate_driver_g5_gate(
        capture.error_count > 0,
        capture.warning_count > 0,
        current_policy.untracked_inputs_observed || untracked_comptime.is_some(),
        initial_policy != &current_policy,
        comptime_verdict.as_ref(),
        template_verdict.as_ref(),
        device_demand_verdict.as_ref(),
        replay_eligibility.as_ref(),
    );
    if !is_gate_clear_for_core_v1(&publish_gate) {
        return Err(format!(
            "combined eligibility gate refused publish: {publish_gate:?}"
        ));
    }
    let reuse_request = build_reuse_request(true, WASM_TARGET_NAME, route, true, caps);

    let encoding = if caps.package_compact_hir {
        PayloadEncoding::CompactText
    } else {
        PayloadEncoding::Text
    };
    let profile = current_policy.tier_lowering.profile.clone();

    let mut validated_modules = Vec::with_capacity(capture.modules.len());
    let mut emitted_module_digests = BTreeMap::new();
    for module in &capture.modules {
        let Some(expected_digest) = &module.expected_digest else {
            return Err(format!(
                "missing pre-plugin payload digest for `{}`",
                module.source
            ));
        };
        if expected_digest.encoding != encoding {
            return Err(format!(
                "pre-plugin payload encoding mismatch for `{}`: expected {:?}, got {:?}",
                module.source, encoding, expected_digest.encoding
            ));
        }
        let bytes = read_verified_module_bytes(transport_dir, &module.document, expected_digest)?;
        emitted_module_digests.insert(module.source.clone(), expected_digest.clone());
        validated_modules.push(ValidatedModuleDocument {
            source_path: module.source.clone(),
            segments: module.segments.clone(),
            document_name: module.document.clone(),
            bytes,
            encoding,
            profile: profile.clone(),
            providers: module.providers.clone(),
            transport_reuse: module.transport_reuse.clone(),
            frontend_skip: module.frontend_skip.clone(),
            comptime_reads: module.comptime_reads.clone(),
        });
    }

    let mut links = Vec::with_capacity(capture.local_links.len());
    for (from_source, binding, target_source) in &capture.local_links {
        let from_module = LogicalModuleId::new(package_id.clone(), from_source.as_str())
            .map_err(|err| err.to_string())?;
        let target_module = LogicalModuleId::new(package_id.clone(), target_source.as_str())
            .map_err(|err| err.to_string())?;
        links.push(PackageLinkRecord {
            from_module,
            binding: binding.clone(),
            target_module,
            kind: PackageLinkKind::Local,
        });
    }

    let admission = PreflightAdmissionFacts {
        warning_free: capture.warning_count == 0,
        error_count: 0,
        warning_count: capture.warning_count as u64,
        hir_validated: capture.hir_validated,
        rational_checked: capture.rational_checked,
        rational_supported: caps.supports_rational,
        target_admission_passed: true,
        output_collision_checked: true,
        emitted_module_digests,
    };
    let publish_input = ValidatedPackagePublishInput {
        package_name: capture.package_name.clone(),
        package_kind: capture.package_kind.clone(),
        manifest_toml: capture.manifest_toml.clone(),
        entry: capture.entry.clone(),
        modules: validated_modules,
        links,
        admission,
        frontend_skip_library_facts: capture.frontend_skip_library_facts.clone(),
    };

    let head_route = v2_head_route_for_package_route(route);
    let store = GenerationStore::for_v2_route(
        cache_store_root(&capture.spec.package_root),
        head_route.clone(),
    );
    let budget = faber_cli::package::ir_cache_control::resolve_storage_budget_from_env();
    let v2_store = radix::program::ir_cache::V2Store::new(store.root());
    let incoming_bytes = unique_digest_bytes(
        &store,
        publish_input.admission.emitted_module_digests.values(),
    );
    let reservation = v2_store
        .reserve_budget(budget, incoming_bytes, &[head_route])
        .map_err(|err| err.to_string())?;
    let capture_ctx = InputCaptureContext {
        package: &package_id,
        spec: &capture.spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &capture.observed_imports,
    };
    let outcome = WholePackageBuildOutcome {
        error_count: 0,
        warning_count: capture.warning_count,
        untracked_reads_observed: untracked_comptime.is_some(),
        untracked_reads_detail: untracked_comptime,
    };
    let result = publish_validated_package_with_all_metadata(
        &store,
        &reuse_request,
        initial_input,
        &capture_ctx,
        initial_policy,
        &current_policy,
        &outcome,
        &publish_input,
        capture.diagnostic_replay.as_ref(),
        capture.template_deps.as_ref(),
        capture.device_demand.as_ref(),
    )
    .map_err(|err| err.to_string())?;
    drop(reservation.commit_rescan());
    phase_counts::record_ir_cache_published();
    let (adm_written, adm_deduped, adm_replaced) = match &result.admission_blob_outcome {
        radix::program::ir_cache::BlobPublishOutcome::Published { .. } => (1u64, 0u64, 0u64),
        radix::program::ir_cache::BlobPublishOutcome::AlreadyPresent { .. } => (0u64, 1u64, 0u64),
        radix::program::ir_cache::BlobPublishOutcome::ReplacedCorrupt { .. } => (1u64, 0u64, 1u64),
    };
    let blobs_written = (result.module_blob_stats.published
        + result.module_blob_stats.replaced_corrupt) as u64
        + adm_written;
    let blobs_deduped = result.module_blob_stats.already_present as u64 + adm_deduped;
    let blobs_replaced_corrupt = result.module_blob_stats.replaced_corrupt as u64 + adm_replaced;
    phase_counts::record_ir_cache_blobs(blobs_written, blobs_deduped, blobs_replaced_corrupt);
    let exact_key = radix::program::ir_cache::compute_exact_package_key(
        &reuse_request,
        initial_input,
        &current_policy,
    )
    .map_err(|reasons| {
        reasons
            .first()
            .map_or_else(|| "exact key ineligible".to_owned(), ToString::to_string)
    })?;
    Ok((result, exact_key, capture.spec.package_root.clone()))
}

/// Ensure `store` has room for `incoming_digests` under `budget` (accounting for `extra_bytes`
/// from sibling cache subtrees such as `outputs/`), deduplicating already-present verified blobs
/// and invoking unified GC once before refusing publication.
#[cfg(feature = "hir-fhir")]
pub(super) fn ensure_publish_budget<'a>(
    store: &GenerationStore,
    budget: StorageBudget,
    extra_bytes: u64,
    incoming_digests: impl IntoIterator<Item = &'a PayloadDigest>,
) -> Result<(), String> {
    if let Some((v2, route)) = store.v2_parts() {
        let incoming = unique_digest_bytes(store, incoming_digests);
        let reservation = v2
            .reserve_budget(budget, incoming, &[route.clone()])
            .map_err(|err| err.to_string())?;
        drop(reservation.commit_rescan());
        return Ok(());
    }
    let mut seen = BTreeSet::new();
    let mut unique_digests = Vec::new();
    let mut raw_incoming_bytes = 0u64;
    for digest in incoming_digests {
        if seen.insert(&digest.sha256) {
            raw_incoming_bytes = raw_incoming_bytes.saturating_add(digest.byte_len);
            unique_digests.push(digest);
        }
    }

    let current_bytes =
        measure_store_bytes_if_exists(store.root()).map_err(|err| err.to_string())?;
    if current_bytes
        .saturating_add(extra_bytes)
        .saturating_add(raw_incoming_bytes)
        <= budget.max_bytes
    {
        return Ok(());
    }

    // Account for deduplicated blobs that are already present and verified before triggering GC.
    let new_bytes = estimate_new_blob_bytes(store, &unique_digests);
    if current_bytes
        .saturating_add(extra_bytes)
        .saturating_add(new_bytes)
        <= budget.max_bytes
    {
        return Ok(());
    }

    let gc_budget = StorageBudget::new(
        budget
            .max_bytes
            .saturating_sub(extra_bytes)
            .saturating_sub(new_bytes),
        budget.stale_tmp_age,
    );
    let report = collect_garbage(store, gc_budget).map_err(|err| err.to_string())?;
    // Re-measure incoming growth in case GC evicted an unreferenced blob matching an incoming digest.
    let post_gc_new_bytes = estimate_new_blob_bytes(store, &unique_digests);
    if report
        .bytes_after
        .saturating_add(extra_bytes)
        .saturating_add(post_gc_new_bytes)
        > budget.max_bytes
    {
        return Err("cache storage budget exceeded".to_owned());
    }
    Ok(())
}

#[cfg(feature = "hir-fhir")]
fn unique_digest_bytes<'a>(
    store: &GenerationStore,
    incoming_digests: impl IntoIterator<Item = &'a PayloadDigest>,
) -> u64 {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::new();
    for digest in incoming_digests {
        if seen.insert(&digest.sha256) {
            unique.push(digest);
        }
    }
    estimate_new_blob_bytes(store, &unique)
}

#[cfg(feature = "hir-fhir")]
fn estimate_new_blob_bytes(store: &GenerationStore, unique_digests: &[&PayloadDigest]) -> u64 {
    let mut new_bytes = 0u64;
    for digest in unique_digests {
        let already_valid = matches!(
            store.blobs().verify_blob(digest),
            Ok(BlobVerifyOutcome::Valid)
        );
        if !already_valid {
            new_bytes = new_bytes.saturating_add(digest.byte_len);
        }
    }
    new_bytes
}

/// Read a prepared module document back from the plugin-writable transport directory without
/// following symlinks and verify it matches the immutable pre-plugin [`PayloadDigest`].
#[cfg(feature = "hir-fhir")]
fn read_verified_module_bytes(
    transport_dir: &Path,
    document: &str,
    expected: &PayloadDigest,
) -> Result<Vec<u8>, String> {
    use std::io::Read;

    let mut components = Path::new(document).components();
    let is_flat_normal = matches!(components.next(), Some(std::path::Component::Normal(_)))
        && components.next().is_none()
        && !document.contains('/')
        && !document.contains('\\');
    if !is_flat_normal {
        return Err(format!("invalid transport document name `{document}`"));
    }

    let dir_meta = std::fs::symlink_metadata(transport_dir)
        .map_err(|err| format!("stat transport dir: {err}"))?;
    if !dir_meta.file_type().is_dir() {
        return Err("transport dir is not a real directory".to_owned());
    }

    let path = transport_dir.join(document);
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = options
        .open(&path)
        .map_err(|err| format!("open {document} without following symlinks: {err}"))?;
    let open_meta = file
        .metadata()
        .map_err(|err| format!("stat open {document}: {err}"))?;
    if !open_meta.file_type().is_file() {
        return Err(format!(
            "transport document `{document}` is not a regular file"
        ));
    }
    let link_meta =
        std::fs::symlink_metadata(&path).map_err(|err| format!("lstat {document}: {err}"))?;
    if !link_meta.file_type().is_file() {
        return Err(format!(
            "transport document `{document}` is a symlink or special file"
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open_meta.dev() != link_meta.dev() || open_meta.ino() != link_meta.ino() {
            return Err(format!(
                "transport document `{document}` changed identity while opening"
            ));
        }
    }
    if open_meta.len() != expected.byte_len {
        return Err(format!(
            "transport document `{document}` byte length mismatch: expected {}, got {}",
            expected.byte_len,
            open_meta.len()
        ));
    }

    let cap = usize::try_from(expected.byte_len).unwrap_or(0);
    let mut bytes = Vec::with_capacity(cap);
    let limit = expected.byte_len.saturating_add(1);
    file.take(limit)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("read {document}: {err}"))?;
    let actual = PayloadDigest::compute(&bytes, expected.encoding);
    if actual != *expected {
        return Err(format!(
            "transport document `{document}` digest mismatch against pre-plugin snapshot"
        ));
    }
    Ok(bytes)
}

#[cfg(feature = "hir-fhir")]
fn build_analysis_config(input_path: &Path, library_home: Option<&Path>) -> radix::Config {
    let mut config = faber_cli::package::apply_manifest_check_budgets(
        faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir),
        input_path,
        None,
        None,
    );
    if let Some(home) = library_home {
        config = config.with_library_home(faber_cli::package::absolutize_path(home));
    }
    config
}

pub(super) fn package_identity(
    spec: &PackageSpec,
) -> Result<(PackageInstanceId, String, Option<String>, String), String> {
    if spec.manifest_backed {
        let manifest = faber_cli::package::read_manifest(&spec.package_root.join("faber.toml"))
            .map_err(|diag| format!("cannot read manifest: {}", diag.message))?;
        let name = manifest.package.name.clone();
        let version = manifest.package.version.clone();
        let edition = manifest.package.edition.clone();
        let kind = Some(manifest.build.kind.clone());
        let id = PackageInstanceId::new(name.as_str(), version.as_str(), "root")
            .map_err(|err| err.to_string())?;
        Ok((id, name, kind, edition))
    } else {
        let name = spec
            .package_root
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .filter(|name| !name.is_empty())
            .unwrap_or("package")
            .to_owned();
        let id = PackageInstanceId::new(name.as_str(), DEFAULT_PACKAGE_VERSION, "root")
            .map_err(|err| err.to_string())?;
        Ok((id, name, None, DEFAULT_PACKAGE_EDITION.to_owned()))
    }
}

pub(super) fn resolve_norma_identity(resolver: &LibraryResolver) -> Result<NormaIdentity, String> {
    let version = env!("CARGO_PKG_VERSION");
    let embedded_digest = faber_cli::package::embedded_runtime_digest();
    let is_embedded_home = |path: &Path| {
        resolver.norma_fallback_home() == Some(path)
            || path
                .parent()
                .and_then(Path::file_name)
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|name| name == format!("faber-runtime-{embedded_digest}"))
    };
    if let Some(home) = resolver.library_home() {
        if is_embedded_home(home) {
            return NormaIdentity::new(
                version,
                format!("embedded:{embedded_digest}"),
                Sha256Hex::of_bytes(
                    format!("faber-embedded-norma:{version}:{embedded_digest}").as_bytes(),
                ),
            )
            .map_err(|err| err.to_string());
        }
        let norma_dir = home.join("norma");
        if norma_dir.is_dir() {
            return NormaIdentity::from_directory(version, "home", &norma_dir)
                .map_err(|err| err.to_string());
        }
    }
    if let Some(fallback) = resolver.norma_fallback_home() {
        if is_embedded_home(fallback) {
            return NormaIdentity::new(
                version,
                format!("embedded:{embedded_digest}"),
                Sha256Hex::of_bytes(
                    format!("faber-embedded-norma:{version}:{embedded_digest}").as_bytes(),
                ),
            )
            .map_err(|err| err.to_string());
        }
        let norma_dir = fallback.join("norma");
        if norma_dir.is_dir() {
            return NormaIdentity::from_directory(version, "embedded", &norma_dir)
                .map_err(|err| err.to_string());
        }
    }
    NormaIdentity::new(version, "absent", Sha256Hex::of_bytes(b"norma-absent"))
        .map_err(|err| err.to_string())
}

#[cfg(feature = "hir-fhir")]
fn build_negotiated_capabilities(target: &str, caps: &Capabilities) -> NegotiatedCapabilities {
    let requested_tiers = caps
        .input_tiers
        .iter()
        .map(|req| TierSchemaSpec::new(map_tier(req.tier), req.schema_version))
        .collect();
    let mut extra_facts = BTreeMap::new();
    extra_facts.insert("output_extension".to_owned(), caps.output_extension.clone());
    extra_facts.insert(
        "library_output_extension".to_owned(),
        caps.library_output_extension.clone().unwrap_or_default(),
    );
    extra_facts.insert(
        "distinct_build_verb".to_owned(),
        caps.distinct_build_verb.to_string(),
    );
    extra_facts.insert("supports_build".to_owned(), caps.supports_build.to_string());
    extra_facts.insert(
        "supports_emit_library".to_owned(),
        caps.supports_emit_library.to_string(),
    );
    extra_facts.insert(
        "supports_package".to_owned(),
        caps.supports_package.to_string(),
    );
    extra_facts.insert("supports_run".to_owned(), caps.supports_run.to_string());
    extra_facts.insert("standalone_air".to_owned(), caps.standalone_air.to_string());
    extra_facts.insert(
        "kir_target".to_owned(),
        caps.kir_target.clone().unwrap_or_default(),
    );
    extra_facts.insert(
        "cache_section".to_owned(),
        format!("{:?}", caps.cache_section),
    );

    NegotiatedCapabilities {
        protocol_version: caps.protocol_version,
        target: target.to_owned(),
        requested_tiers,
        compact_encoding: caps.package_compact_hir,
        reduced_providers: caps.package_omit_local_providers,
        package_files_v1: caps.package_files_v1,
        supports_rational: caps.supports_rational,
        host_float_widen: caps.host_float_widen,
        plugin_compatibility: Some(format!("faber-emit-{target}@p{}", caps.protocol_version)),
        extra_facts,
    }
}

#[cfg(feature = "hir-fhir")]
fn map_tier(tier: Tier) -> ArtifactTier {
    match tier {
        Tier::Hir => ArtifactTier::Hir,
        Tier::Air => ArtifactTier::Air,
        Tier::Mir => ArtifactTier::Mir,
        Tier::Lir => ArtifactTier::Lir,
        Tier::Kir => ArtifactTier::Kir,
    }
}

#[cfg(feature = "hir-fhir")]
pub(super) fn build_reuse_request(
    cache_enabled: bool,
    target: &str,
    route: PackageRouteKind,
    package_mode: bool,
    caps: &Capabilities,
) -> WholePackageReuseRequest {
    let provider_carriage = if caps.package_omit_local_providers {
        ProviderCarriageMode::OmitCarried
    } else {
        ProviderCarriageMode::IncludeCarried
    };
    WholePackageReuseRequest {
        cache_enabled,
        target: target.to_owned(),
        route,
        package_mode,
        provider_carriage,
        capabilities: build_negotiated_capabilities(target, caps),
    }
}

pub(super) fn compiled_features() -> BTreeSet<String> {
    let mut features = BTreeSet::new();
    for (enabled, name) in [
        (cfg!(feature = "hir-fhir"), "hir-fhir"),
        (cfg!(feature = "hir-faber"), "hir-faber"),
        (cfg!(feature = "mir-clif"), "mir-clif"),
        (cfg!(feature = "mir-fmir"), "mir-fmir"),
        (cfg!(feature = "mir-metal"), "mir-metal"),
        (cfg!(feature = "run"), "run"),
        (cfg!(feature = "device"), "device"),
        (cfg!(feature = "device-runtime"), "device-runtime"),
        (cfg!(feature = "kir"), "kir"),
        (cfg!(feature = "lir"), "lir"),
    ] {
        if enabled {
            features.insert(name.to_owned());
        }
    }
    features
}

#[cfg(feature = "hir-fhir")]
fn build_effective_policy(
    route: PackageRouteKind,
    edition: &str,
    caps: &Capabilities,
    config: &radix::Config,
) -> Result<EffectivePolicyFingerprint, String> {
    let hir_schema_version = caps
        .input_tiers
        .iter()
        .find(|req| req.tier == Tier::Hir)
        .map_or(0, |req| req.schema_version);
    let build_identity = producer_build_identity();

    let locale_name = faber_cli::package::DEFAULT_CODE_LOCALE;
    let pack =
        faber_cli::package::embedded_conversion_locale_pack(locale_name).map_err(|diag| {
            format!(
                "cannot load default locale pack `{locale_name}`: {}",
                diag.message
            )
        })?;
    let reader = ReaderPackFingerprint::from_pack(
        locale_name,
        &pack,
        false,
        config.identity_library_member_surfaces,
    )
    .map_err(|err| err.to_string())?;

    let command_mode = match route {
        PackageRouteKind::Build => CommandMode::Build,
        PackageRouteKind::Emit => CommandMode::Emit,
        PackageRouteKind::Other => return Err("unsupported command mode for IR cache".to_owned()),
    };
    let mode = ModeAndLintPolicy {
        command_mode,
        is_test_section: false,
        self_test_import: None,
        deny_warnings: false,
        deny_deprecated: false,
        rules: Vec::new(),
        cap: DiagnosticCapPolicy::None,
        complexity_budget: config.complexity_budget,
        kernel_complexity_budget: config.kernel_complexity_budget,
        header_comment_budget: config.header_comment_budget,
        lint_annotation_bindings: BTreeMap::new(),
    }
    .with_driver_diagnostic_policy(&config.diagnostic_policy);

    let mut extra_lowering_switches = BTreeMap::new();
    extra_lowering_switches.insert(
        "package_compact_hir".to_owned(),
        caps.package_compact_hir.to_string(),
    );

    let profile = TierProfile {
        schema_version: hir_schema_version,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        policy: TierPolicy::Hir {
            host_float_widen: caps.host_float_widen,
            init_mode: HirInitMode::Eager,
        },
    };
    let wire_shape_digest = Sha256Hex::of_bytes(
        format!(
            "hir-fhir-schema-v{hir_schema_version}:shape={:016x}:compact={}",
            radix_hir_fhir::wire_shape_hash(),
            caps.package_compact_hir
        )
        .as_bytes(),
    );
    let tier_lowering = TierLoweringPolicy {
        profile,
        wire_shape_digest,
        deny_kernel_tiers: config.deny_kernel_tiers,
        deterministic_kernels: config.deterministic_kernels,
        providers_none: config.providers_none,
        no_fuse: config.no_fuse,
        preserve_imported_param_access_markers: config.preserve_imported_param_access_markers,
        allow_bodyless_functions: config.allow_bodyless_functions,
        cross_module_numeric_specialize: format!("{:?}", config.cross_module_numeric_specialize),
        device_mode: format!("{:?}", config.device_mode),
        kernel_lowering: format!("{:?}", config.kernel_lowering),
        stream_chunk_bytes: config.stream_chunk_bytes.map(std::num::NonZeroU64::get),
        extra_lowering_switches,
    };

    let target_policy = TargetPolicyInputs {
        target_identity: WASM_TARGET_NAME.to_owned(),
        target_explicit: true,
        plugin_compatibility: Some(format!(
            "faber-emit-{WASM_TARGET_NAME}@p{}",
            caps.protocol_version
        )),
        target_knobs: BTreeMap::new(),
        function_bindings: BTreeMap::new(),
        type_bindings: BTreeMap::new(),
        annotation_bindings: BTreeMap::new(),
        target_bindings_explicit: false,
    };

    Ok(EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: env!("CARGO_PKG_VERSION").to_owned(),
            build_identity,
            features: compiled_features(),
        },
        reader,
        source: SourcePolicyInputs {
            edition: edition.to_owned(),
            edition_explicit: false,
            frontmatter: BTreeMap::new(),
        },
        mode,
        embedded_inputs: BTreeMap::new(),
        tier_lowering,
        target: target_policy,
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    })
}

#[cfg(feature = "hir-fhir")]
pub(super) fn observed_imports_from_fingerprint(
    package_root: &Path,
    fingerprint: &PackageInputFingerprint,
) -> Vec<ObservedImport> {
    fingerprint
        .resolved_imports
        .iter()
        .map(|edge| ObservedImport {
            from_file: package_root.join(&edge.from_module.source_path),
            specifier: edge.specifier.clone(),
            alias: edge.alias.clone(),
            import_kind: edge.import_kind,
        })
        .collect()
}

#[cfg(feature = "hir-fhir")]
fn check_cached_output_collisions(
    package_root: &Path,
    resolver: &LibraryResolver,
    modules: &[radix::program::ir_cache::PersistedModuleEntry],
    fingerprint: &PackageInputFingerprint,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
) -> Result<(), Failure> {
    for output in [build_output, browser_output].into_iter().flatten() {
        for module in modules {
            emitter_plugin::check_build_collision(output, &package_root.join(&module.source))?;
        }
        for edge in &fingerprint.resolved_imports {
            if let radix::program::ir_cache::ImportTargetIdentity::Library {
                provider,
                interface_rel_path,
                ..
            } = &edge.target
                && let Some(library) = fingerprint.selected_libraries.get(provider)
            {
                if let Ok(Some(resolved)) = resolver.resolve(&edge.specifier) {
                    emitter_plugin::check_build_collision(output, &resolved.interface_path)?;
                } else if Path::new(&library.root_path).is_absolute() {
                    let interface_path = PathBuf::from(&library.root_path).join(interface_rel_path);
                    emitter_plugin::check_build_collision(output, &interface_path)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "hir-fhir")]
fn build_transport_spec(
    pinned: &radix::program::ir_cache::PinnedGeneration,
    record: &radix::program::ir_cache::PersistedPackageAdmissionRecord,
    expose_module_digests: bool,
) -> Result<TransportPackageSpec, String> {
    let manifest = pinned.manifest();
    let mut modules = Vec::with_capacity(record.manifest_metadata.modules.len());
    for entry in &record.manifest_metadata.modules {
        let Some(artifact) = manifest.artifacts.iter().find(|candidate| {
            candidate.module.source_path == entry.source && candidate.tier == ArtifactTier::Hir
        }) else {
            return Err(format!(
                "pinned generation missing HIR artifact for `{}`",
                entry.source
            ));
        };
        let imports = manifest
            .links
            .iter()
            .filter(|link| {
                link.kind == PackageLinkKind::Local && link.from_module.source_path == entry.source
            })
            .map(|link| TransportImportSpec {
                binding: link.binding.clone(),
                source: link.target_module.source_path.clone(),
            })
            .collect();
        let providers = entry
            .providers
            .iter()
            .map(|provider| TransportProviderSpec {
                binding: provider.binding.clone(),
                selective: provider.selective,
                provider: provider.provider.clone(),
                module: provider.module.clone(),
                visibility: provider.visibility.clone(),
            })
            .collect();
        let module_digest = if expose_module_digests {
            entry
                .transport_reuse
                .as_ref()
                .and_then(|evidence| evidence.verified_digest())
                .map(|digest| digest.as_str().to_owned())
        } else {
            None
        };
        modules.push(StagedModuleSpec {
            source: entry.source.clone(),
            segments: entry.segments.clone(),
            document: entry.document.clone(),
            artifact: artifact.clone(),
            imports,
            providers,
            module_digest,
        });
    }
    Ok(TransportPackageSpec {
        manifest: record.manifest_metadata.manifest_toml.clone(),
        entry: record.manifest_metadata.entry.clone(),
        modules,
        device: None,
    })
}

/// Pinned baseline generation paired with a successful summary-backed incremental package
/// analysis (`#339`). Dropping this value releases the reader pin lease.
#[cfg(feature = "hir-fhir")]
pub(super) struct PinnedFrontendSkip {
    pub(super) pinned: radix::program::ir_cache::PinnedGeneration,
    pub(super) incremental: radix::program::analyze::IncrementalPackageProgram,
    pub(super) package_name: String,
    pub(super) package_version: String,
    pub(super) package_kind: Option<String>,
    pub(super) edition: String,
    pub(super) config: radix::Config,
    pub(super) replayed_diagnostics: Vec<String>,
    pub(super) diagnostic_replay: Option<DiagnosticReplayRecord>,
    pub(super) template_deps: Option<PackageTemplateDeps>,
}

/// Outcome of attempting summary-backed frontend skipping (`#339`).
#[cfg(feature = "hir-fhir")]
pub(super) enum FrontendSkipLookup {
    /// Verified incremental analysis skipped at least one unchanged module without fabricating a
    /// placeholder `AnalyzedModule`.
    Hit(Box<PinnedFrontendSkip>),
    /// Fail-closed miss; caller must run full `preflight_external_input`.
    Fallback { reason: String },
}

/// Capture a [`PackageTemplateDeps`] snapshot from a completed [`AnalyzedProgram`] (`#346`,
/// `#602`). Fail-open: returns `None` if capture fails validation.
#[cfg(feature = "hir-fhir")]
pub(super) fn capture_template_deps(
    package_id: PackageInstanceId,
    program: &radix::program::analyze::AnalyzedProgram,
    policy_digest: Option<Sha256Hex>,
) -> Option<PackageTemplateDeps> {
    capture_template_deps_from_analyzed_program(package_id, program, policy_digest).ok()
}

/// Capture a [`DeviceDemandSnapshot`] from a completed [`AnalyzedProgram`] only when it contains
/// explicit device roots, `kernel` functions, or caller-driven device demand edges (`#347`, `#603`).
#[cfg(feature = "hir-fhir")]
pub(super) fn capture_device_demand_if_applicable(
    program: &radix::program::analyze::AnalyzedProgram,
    config: &radix::Config,
) -> Option<DeviceDemandSnapshot> {
    let package_id = package_instance_id_for_input(&program.spec.package_root)?;
    capture_device_demand_snapshot_if_applicable(package_id, program, config)
        .ok()
        .flatten()
}

/// Evaluate persisted G1 `comptime_reads` manifests for exact-hit admission (`#345`, `#601`).
#[cfg(feature = "hir-fhir")]
fn evaluate_comptime_for_exact_hit(
    package_root: &Path,
    modules: &[radix::program::ir_cache::PersistedModuleEntry],
) -> (Option<ComptimeReuseVerdict>, Option<String>) {
    if !modules.iter().any(|module| module.comptime_reads.is_some()) {
        return (None, None);
    }
    match super::ir_cache_comptime::verify_persisted_comptime_reads_for_exact_hit(
        package_root,
        modules,
    ) {
        Ok(()) => (Some(ComptimeReuseVerdict::Unchanged), None),
        Err(reason) => (
            Some(ComptimeReuseVerdict::ClosureInvalidation {
                reasons: vec![ComptimeUnknownReadReason::DynamicOrUntrackedRead {
                    module: package_root
                        .file_name()
                        .and_then(std::ffi::OsStr::to_str)
                        .unwrap_or("package")
                        .to_owned(),
                    detail: reason.clone(),
                }],
            }),
            Some(reason),
        ),
    }
}

/// Verify the persisted [`PackageTemplateDeps`] blob for exact-hit reuse (`#346`, `#602`).
#[cfg(feature = "hir-fhir")]
fn evaluate_template_deps_for_exact_hit(
    pinned: &radix::program::ir_cache::PinnedGeneration,
    admission_record: &radix::program::ir_cache::PersistedPackageAdmissionRecord,
) -> (Option<TemplateReuseVerdict>, Option<String>) {
    if admission_record.template_deps_digest.is_none() {
        return (None, None);
    }
    match load_template_deps_record(pinned, admission_record) {
        Ok(Some(deps)) => {
            if let Some(reason) = deps.first_miss_reason() {
                (
                    Some(TemplateReuseVerdict::ConservativeMiss {
                        reasons: vec![reason.clone()],
                    }),
                    Some(format!("template dependency conservative miss: {reason}")),
                )
            } else {
                (Some(TemplateReuseVerdict::Reusable), None)
            }
        }
        Ok(None) => (
            Some(TemplateReuseVerdict::ConservativeMiss {
                reasons: vec![TemplateMissReason::InvalidRecord {
                    detail: "missing persisted template deps record".to_owned(),
                }],
            }),
            Some("missing persisted template deps record".to_owned()),
        ),
        Err(err) => {
            let reason = err.to_string();
            (
                Some(TemplateReuseVerdict::ConservativeMiss {
                    reasons: vec![TemplateMissReason::InvalidRecord {
                        detail: reason.clone(),
                    }],
                }),
                Some(reason),
            )
        }
    }
}

/// Verify the persisted [`DeviceDemandSnapshot`] blob for exact-hit reuse against the live
/// device/numerical qualification policy (`#347`, `#603`).
#[cfg(feature = "hir-fhir")]
fn evaluate_device_demand_for_exact_hit(
    pinned: &radix::program::ir_cache::PinnedGeneration,
    admission_record: &radix::program::ir_cache::PersistedPackageAdmissionRecord,
    config: &radix::Config,
) -> (Option<DeviceDemandReuseVerdict>, Option<String>) {
    if admission_record.device_demand_digest.is_none() {
        return (None, None);
    }
    let live_policy = DeviceDemandPolicyProfile::from_config(config);
    match load_device_demand_record(pinned, admission_record) {
        Ok(Some(snapshot)) => {
            let plan = plan_device_demand_invalidation(
                Some(&snapshot),
                &live_policy,
                &BTreeMap::new(),
                &[],
            );
            let miss = plan
                .verdict
                .reasons()
                .first()
                .map(|r| format!("device demand fallback: {r}"));
            (Some(plan.verdict), miss)
        }
        Ok(None) => (
            Some(DeviceDemandReuseVerdict::FullFallback {
                reasons: vec![DemandFallbackReason::MissingBaseline],
            }),
            Some("missing persisted device demand snapshot".to_owned()),
        ),
        Err(err) => {
            let reason = err.to_string();
            (
                Some(DeviceDemandReuseVerdict::FullFallback {
                    reasons: vec![DemandFallbackReason::UnsupportedEvidence {
                        detail: reason.clone(),
                    }],
                }),
                Some(reason),
            )
        }
    }
}

/// Load and fail-closed check the persisted [`PackageTemplateDeps`] baseline for frontend skipping.
#[cfg(feature = "hir-fhir")]
fn load_template_deps_for_frontend_skip(
    pinned: &radix::program::ir_cache::PinnedGeneration,
    admission_record: &radix::program::ir_cache::PersistedPackageAdmissionRecord,
) -> Result<Option<PackageTemplateDeps>, String> {
    match load_template_deps_record(pinned, admission_record) {
        Ok(Some(deps)) => {
            if let Some(reason) = deps.first_miss_reason() {
                return Err(format!("template dependency conservative miss: {reason}"));
            }
            Ok(Some(deps))
        }
        Ok(None) => Ok(None),
        Err(err) => Err(err.to_string()),
    }
}

/// Derive the [`PackageInstanceId`] for a discovered package input path.
#[cfg(feature = "hir-fhir")]
pub(super) fn package_instance_id_for_input(input: &Path) -> Option<PackageInstanceId> {
    let spec = faber_cli::package::discover_package(input).ok()?;
    let (package_id, _name, _kind, _edition) = package_identity(&spec).ok()?;
    Some(package_id)
}

/// Attempt summary-backed incremental package analysis after an exact-hit miss (`#339`).
///
/// Only freshly analyzed nodes run `preflight_external_emitter_node` and `reject_rational_route`.
/// Output collisions are checked for ALL nodes (fresh and skipped). Any missing evidence, policy
/// mismatch, unsupported construct, warning, or fallback forces clean full analysis.
#[cfg(feature = "hir-fhir")]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn try_analyze_with_frontend_skip(
    ctx: &ExactHitContext<'_>,
) -> Result<FrontendSkipLookup, Failure> {
    try_analyze_with_frontend_skip_inner(ctx, true)
}

/// Variant called immediately after [`try_serve_exact_hit_or_output`] returned `Miss`.
///
/// A single-module baseline cannot skip its sole module after an exact-hit miss, so return
/// `Fallback` before loading replay/template/device records or parsing/analyzing the file.
#[cfg(feature = "hir-fhir")]
pub(super) fn try_analyze_with_frontend_skip_after_exact_miss(
    ctx: &ExactHitContext<'_>,
) -> Result<FrontendSkipLookup, Failure> {
    try_analyze_with_frontend_skip_inner(ctx, false)
}

#[cfg(feature = "hir-fhir")]
fn try_analyze_with_frontend_skip_inner(
    ctx: &ExactHitContext<'_>,
    allow_single_module: bool,
) -> Result<FrontendSkipLookup, Failure> {
    if !is_v1_route_candidate(ctx.target, ctx.package_mode, false, false, false, false)
        || !ctx.caps.package_omit_local_providers
        || !is_hir_only_capabilities(ctx.caps)
    {
        return Ok(FrontendSkipLookup::Fallback {
            reason: "route or capabilities ineligible for frontend skip".to_owned(),
        });
    }
    let hir_schema_version = ctx
        .caps
        .input_tiers
        .iter()
        .find(|req| req.tier == Tier::Hir)
        .map_or(0, |req| req.schema_version);
    if hir_schema_version == 0 || hir_schema_version != radix_hir_fhir::SCHEMA_VERSION {
        return Ok(FrontendSkipLookup::Fallback {
            reason: "HIR schema version mismatch".to_owned(),
        });
    }
    let input_path = faber_cli::package::absolutize_path(Path::new(ctx.input));
    let spec = match faber_cli::package::discover_package(&input_path) {
        Ok(spec) => spec,
        Err(diagnostic) => {
            return Ok(FrontendSkipLookup::Fallback {
                reason: format!(
                    "package discovery failed: {}",
                    diagnostic.issue().unwrap_or("invalid_package")
                ),
            });
        }
    };
    let (package_id, package_name, package_kind, edition) = match package_identity(&spec) {
        Ok(identity) => identity,
        Err(reason) => return Ok(FrontendSkipLookup::Fallback { reason }),
    };
    let config = build_analysis_config(&input_path, ctx.library_home);
    let resolver =
        match faber_cli::package::library_resolver_for_package(&config, &spec.package_root) {
            Ok(resolver) => resolver,
            Err(_) => {
                return Ok(FrontendSkipLookup::Fallback {
                    reason: "library resolver setup failed".to_owned(),
                });
            }
        };
    let norma_identity = match resolve_norma_identity(&resolver) {
        Ok(identity) => identity,
        Err(reason) => return Ok(FrontendSkipLookup::Fallback { reason }),
    };
    let live_policy = match build_effective_policy(ctx.route, &edition, ctx.caps, &config) {
        Ok(policy) => policy,
        Err(reason) => return Ok(FrontendSkipLookup::Fallback { reason }),
    };
    let policy_digest = match live_policy.compute_digest() {
        Ok(digest) => digest,
        Err(err) => {
            return Ok(FrontendSkipLookup::Fallback {
                reason: err.to_string(),
            });
        }
    };
    let encoding = if ctx.caps.package_compact_hir {
        PayloadEncoding::CompactText
    } else {
        PayloadEncoding::Text
    };
    let Some(baseline_meta) = open_baseline_metadata(
        &spec.package_root,
        &package_id,
        ctx.route,
        &policy_digest,
        ctx.caps.supports_rational,
        true,
    ) else {
        return Ok(FrontendSkipLookup::Fallback {
            reason: "no compatible pinned baseline generation".to_owned(),
        });
    };
    if !allow_single_module
        && baseline_meta
            .admission_record
            .manifest_metadata
            .modules
            .len()
            <= 1
    {
        drop(baseline_meta);
        return Ok(FrontendSkipLookup::Fallback {
            reason: "single-module package cannot skip on exact miss".to_owned(),
        });
    }
    let record = &baseline_meta.admission_record;
    let baseline_replay = match load_diagnostic_replay_record(&baseline_meta.pinned, record) {
        Ok(replay) => replay,
        Err(reason) => {
            drop(baseline_meta);
            return Ok(FrontendSkipLookup::Fallback {
                reason: reason.to_string(),
            });
        }
    };
    let baseline_template_deps =
        match load_template_deps_for_frontend_skip(&baseline_meta.pinned, record) {
            Ok(deps) => deps,
            Err(reason) => {
                drop(baseline_meta);
                return Ok(FrontendSkipLookup::Fallback { reason });
            }
        };
    let (baseline_device_demand_verdict, baseline_device_demand_miss) =
        evaluate_device_demand_for_exact_hit(&baseline_meta.pinned, record, &config);
    if record.device_demand_digest.is_some() {
        let reason = baseline_device_demand_miss.unwrap_or_else(|| {
            "device-bearing package ineligible for non-device frontend skip".to_owned()
        });
        drop(baseline_meta);
        return Ok(FrontendSkipLookup::Fallback { reason });
    }
    let baseline_template_verdict = baseline_template_deps.as_ref().map(|deps| {
        deps.first_miss_reason()
            .map_or(TemplateReuseVerdict::Reusable, |reason| {
                TemplateReuseVerdict::ConservativeMiss {
                    reasons: vec![reason.clone()],
                }
            })
    });
    let (baseline_comptime_verdict, _) =
        evaluate_comptime_for_exact_hit(&spec.package_root, &record.manifest_metadata.modules);
    let baseline_replay_verified = baseline_replay.is_some();
    let baseline = match FrontendSkipBaseline::from_pinned_record_with_replay_and_template_deps(
        &baseline_meta.pinned,
        &record.input_fingerprint,
        &policy_digest,
        encoding,
        hir_schema_version,
        radix_hir_fhir::wire_shape_hash(),
        ctx.caps.host_float_widen,
        ctx.caps.supports_rational,
        record.admission.warning_free,
        baseline_replay_verified,
        record.admission.hir_validated,
        record.admission.rational_checked,
        record.admission.rational_supported,
        &record.manifest_metadata.modules,
        record.frontend_skip_library_facts.as_ref(),
        baseline_template_deps,
    ) {
        Ok(baseline) => baseline,
        Err(reason) => {
            drop(baseline_meta);
            return Ok(FrontendSkipLookup::Fallback {
                reason: reason.to_string(),
            });
        }
    };

    let lazy_reload_ctx = radix::program::ir_cache::LazyReloadContext {
        pinned: &baseline_meta.pinned,
        admission_record: &baseline_meta.admission_record,
        expected_target: ctx.target,
        expected_route: ctx.route,
    };
    let (attempt_res, observed) = radix::program::analyze::phase_counts::measure(|| {
        radix::program::analyze::analyze_package_with_frontend_skip_and_lazy_reload(
            &config,
            &input_path,
            &faber_cli::package::faber_analysis_seams(),
            &package_id,
            &baseline,
            norma_identity,
            Some(&lazy_reload_ctx),
        )
    });
    let attempt = match attempt_res {
        Ok(attempt) => attempt,
        Err(diagnostics) => {
            phase_counts::absorb_preflight(observed);
            return Err(Failure::new(
                faber_cli::exit_status::DATA_ERROR,
                diagnostics
                    .iter()
                    .map(radix::module::diagnostics::render_plain)
                    .collect::<Vec<_>>()
                    .join("\n"),
            ));
        }
    };

    let incremental = match attempt {
        radix::program::analyze::FrontendSkipAttempt::Incremental(program) => {
            phase_counts::absorb_preflight(observed);
            *program
        }
        radix::program::analyze::FrontendSkipAttempt::Fallback { reason } => {
            phase_counts::absorb_lazy_reload_metrics(observed);
            drop(baseline_meta);
            return Ok(FrontendSkipLookup::Fallback {
                reason: reason.to_string(),
            });
        }
    };

    let has_errors = incremental
        .diagnostics
        .iter()
        .any(|d| d.severity == radix::module::diagnostics::Severity::Error);
    let skip_gate = evaluate_driver_g5_gate(
        has_errors,
        false,
        live_policy.untracked_inputs_observed,
        false,
        baseline_comptime_verdict.as_ref(),
        baseline_template_verdict.as_ref(),
        baseline_device_demand_verdict.as_ref(),
        None,
    );
    if !is_gate_clear_for_core_v1(&skip_gate) {
        drop(baseline_meta);
        return Ok(FrontendSkipLookup::Fallback {
            reason: format!("combined eligibility gate refused reuse: {skip_gate:?}"),
        });
    }

    let plugin = format!("faber-emit-{}", ctx.target);
    let canonical = radix::module::codegen::Target::ALL
        .iter()
        .find(|candidate| candidate.external_emitter_plugin() == Some(plugin.as_str()))
        .map_or(ctx.target, |candidate| candidate.as_str());

    for node in incremental.nodes.values() {
        let (path, expanded_libs) = match node {
            radix::program::analyze::IncrementalPackageNode::Analyzed(analyzed) => {
                radix::program::analyze::preflight_external_emitter_node(
                    &analyzed.path,
                    &analyzed.analysis,
                    canonical,
                    &plugin,
                )
                .map_err(|error| {
                    Failure::new(
                        faber_cli::exit_status::DATA_ERROR,
                        radix::module::diagnostics::render_plain(&error),
                    )
                })?;
                if !ctx.caps.supports_rational {
                    use radix::module::codegen::input::CodegenAnalysis;
                    analyzed
                        .analysis
                        .reject_rational_route(ctx.target, false)
                        .map_err(emitter_plugin::rational_failure)?;
                }
                (&analyzed.path, &analyzed.expanded_library_imports)
            }
            radix::program::analyze::IncrementalPackageNode::Skipped(skipped)
            | radix::program::analyze::IncrementalPackageNode::ReloadedLazy(skipped) => {
                (&skipped.path, &skipped.expanded_library_imports)
            }
        };
        for output in [ctx.build_output, ctx.browser_output].into_iter().flatten() {
            emitter_plugin::check_build_collision(output, path)?;
            for binding in expanded_libs {
                emitter_plugin::check_build_collision(output, &binding.module.interface_path)?;
            }
        }
    }

    let (replayed_diagnostics, updated_replay) = match replay_diagnostics_for_skipped_units(
        baseline_replay.as_ref(),
        &incremental,
        &config,
        None,
    ) {
        Ok(pair) => pair,
        Err(SkippedReplayError::Fallback(reason)) => {
            drop(baseline_meta);
            return Ok(FrontendSkipLookup::Fallback { reason });
        }
        Err(SkippedReplayError::PromotedError(failure)) => {
            drop(baseline_meta);
            return Err(failure);
        }
    };

    let package_version = if spec.manifest_backed {
        faber_cli::package::read_manifest(&spec.package_root.join("faber.toml")).map_or_else(
            |_| DEFAULT_PACKAGE_VERSION.to_owned(),
            |m| m.package.version,
        )
    } else {
        DEFAULT_PACKAGE_VERSION.to_owned()
    };

    let replay_has_warnings = incremental
        .diagnostics
        .iter()
        .any(|d| d.severity == radix::module::diagnostics::Severity::Warning);
    let replay_eligibility =
        updated_replay
            .as_ref()
            .map(|record| DiagnosticReplayEligibility::Eligible {
                record_digest: record.record_digest.clone(),
                diagnostic_count: replayed_diagnostics.len(),
                warning_count: usize::from(replay_has_warnings),
                error_count: 0,
                suppressed_count: 0,
            });
    let final_gate = evaluate_driver_g5_gate(
        has_errors,
        replay_has_warnings,
        live_policy.untracked_inputs_observed,
        false,
        baseline_comptime_verdict.as_ref(),
        baseline_template_verdict.as_ref(),
        baseline_device_demand_verdict.as_ref(),
        replay_eligibility.as_ref(),
    );
    if !is_gate_clear_for_core_v1(&final_gate) {
        drop(baseline_meta);
        return Ok(FrontendSkipLookup::Fallback {
            reason: format!("combined eligibility gate refused reuse: {final_gate:?}"),
        });
    }

    let updated_template_deps = incremental.template_deps.clone();
    Ok(FrontendSkipLookup::Hit(Box::new(PinnedFrontendSkip {
        pinned: baseline_meta.pinned,
        incremental,
        package_name,
        package_version,
        package_kind,
        edition,
        config,
        replayed_diagnostics,
        diagnostic_replay: updated_replay,
        template_deps: updated_template_deps,
    })))
}

#[cfg(feature = "hir-fhir")]
pub(super) enum SkippedReplayError {
    Fallback(String),
    PromotedError(Failure),
}

/// Replay raw [`radix::module::diagnostics::Diagnostic`] values for skipped/reloaded modules
/// during an incremental `faber check` run, returning `(diagnostics, updated_replay_record)`.
#[cfg(feature = "hir-fhir")]
pub(super) fn replay_diagnostic_list_for_skipped_units(
    baseline_replay: Option<&DiagnosticReplayRecord>,
    incremental: &radix::program::analyze::IncrementalPackageProgram,
    config: &radix::Config,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) -> Result<
    (
        Vec<radix::module::diagnostics::Diagnostic>,
        Option<DiagnosticReplayRecord>,
    ),
    String,
> {
    use radix::program::analyze::IncrementalPackageNode;

    let Some(baseline_record) = baseline_replay else {
        return Ok((Vec::new(), None));
    };
    if !baseline_record.suppressed_facts_complete
        || baseline_record.provider_failures.has_failures()
        || baseline_record
            .provider_failures
            .untracked_dependencies_observed
        || baseline_record.error_count() > 0
    {
        return Err("baseline diagnostic replay record is incomplete".to_owned());
    }
    let live_policy = DiagnosticReplayPolicy::from_config(config);
    if live_policy.may_suppress() {
        return Err("live diagnostic policy may suppress warnings".to_owned());
    }
    if baseline_record.producer_policy.edition != live_policy.edition
        || !baseline_record
            .producer_policy
            .lint_budgets_match(&live_policy)
    {
        return Err("baseline diagnostic replay policy mismatch".to_owned());
    }

    let root = &incremental.spec.package_root;
    let mut skipped_sources = BTreeSet::new();
    let mut skipped_live_sources = BTreeMap::new();
    let mut all_modules = BTreeMap::new();

    for node in incremental.nodes.values() {
        let (path, is_skipped, scoped_policies) = match node {
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => (&skipped.path, true, None),
            IncrementalPackageNode::Analyzed(analyzed) => (
                &analyzed.path,
                false,
                Some(&analyzed.analysis.scoped_policies),
            ),
        };
        let Ok(rel_path) = path.strip_prefix(root) else {
            return Err("incremental module path escapes package root".to_owned());
        };
        let rel = rel_path.to_string_lossy().replace('\\', "/");
        let source_text = std::fs::read_to_string(path)
            .map_err(|err| format!("cannot read `{rel}` for diagnostic replay: {err}"))?;
        if is_skipped {
            let Some(base_state) = baseline_record.modules.get(&rel) else {
                return Err(format!(
                    "baseline diagnostic replay missing skipped module `{rel}`"
                ));
            };
            skipped_sources.insert(rel.clone());
            skipped_live_sources.insert(rel.clone(), source_text);
            all_modules.insert(rel, base_state.clone());
        } else {
            let recorded_scopes: Vec<RecordedScopedPolicy> = scoped_policies
                .into_iter()
                .flatten()
                .map(RecordedScopedPolicy::from_semantic)
                .collect();
            if recorded_scopes
                .iter()
                .any(|scope| scope.level == RecordedDirectiveLevel::Allow)
            {
                return Err(format!(
                    "fresh module `{rel}` introduces scoped allow directive"
                ));
            }
            let has_deprecated_decls = source_text.contains("@ faber deprecated");
            let deprecation = RecordedDeprecationState::build(
                &live_policy.edition,
                Vec::new(),
                has_deprecated_decls,
            );
            all_modules.insert(
                rel.clone(),
                ModuleDiagnosticState {
                    source_path: rel,
                    source_sha256: Sha256Hex::of_bytes(source_text.as_bytes()),
                    scoped_policies: recorded_scopes,
                    deprecation,
                },
            );
        }
    }

    let mut skipped_facts = Vec::new();
    let mut skipped_modules_map = BTreeMap::new();
    for rel in &skipped_sources {
        if let Some(state) = all_modules.get(rel) {
            skipped_modules_map.insert(rel.clone(), state.clone());
        }
    }
    for fact in &baseline_record.diagnostics {
        let Some(source_path) = &fact.source_path else {
            return Err("baseline diagnostic lacks module attribution".to_owned());
        };
        if skipped_sources.contains(source_path) {
            let mut reindexed = fact.clone();
            reindexed.order_index = u32::try_from(skipped_facts.len())
                .map_err(|_| "diagnostic replay index overflow".to_owned())?;
            skipped_facts.push(reindexed);
        }
    }
    if skipped_facts.is_empty() {
        return Ok((Vec::new(), None));
    }

    let skipped_record = DiagnosticReplayRecord::build(
        baseline_record.producer_policy.clone(),
        baseline_record.policy_scope_mode,
        true,
        0,
        skipped_modules_map,
        ProviderFailureState::clean(),
        skipped_facts.clone(),
    )
    .map_err(|err| err.to_string())?;

    let clean_failures = ProviderFailureState::clean();
    let request = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &skipped_live_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: true,
    };
    let diagnostics = match replay_diagnostics_for_hit(&skipped_record, &request, locale_pack) {
        DiagnosticReplayOutcome::Hit(hit) => hit.diagnostics,
        DiagnosticReplayOutcome::Miss(reasons) => {
            let reason = reasons.first().map_or_else(
                || "diagnostic replay mismatch".to_owned(),
                ToString::to_string,
            );
            return Err(reason);
        }
    };
    let updated_record = DiagnosticReplayRecord::build(
        live_policy,
        baseline_record.policy_scope_mode,
        true,
        0,
        all_modules,
        ProviderFailureState::clean(),
        skipped_facts,
    )
    .map_err(|err| err.to_string())?;
    Ok((diagnostics, Some(updated_record)))
}

#[cfg(feature = "hir-fhir")]
fn replay_diagnostics_for_skipped_units(
    baseline_replay: Option<&DiagnosticReplayRecord>,
    incremental: &radix::program::analyze::IncrementalPackageProgram,
    config: &radix::Config,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) -> Result<(Vec<String>, Option<DiagnosticReplayRecord>), SkippedReplayError> {
    use radix::program::analyze::IncrementalPackageNode;

    let Some(baseline_record) = baseline_replay else {
        return Ok((Vec::new(), None));
    };
    if !baseline_record.suppressed_facts_complete
        || baseline_record.provider_failures.has_failures()
        || baseline_record
            .provider_failures
            .untracked_dependencies_observed
        || baseline_record.error_count() > 0
    {
        return Err(SkippedReplayError::Fallback(
            "baseline diagnostic replay record is incomplete".to_owned(),
        ));
    }
    let live_policy = DiagnosticReplayPolicy::from_config(config);
    if live_policy.may_suppress() {
        return Err(SkippedReplayError::Fallback(
            "live diagnostic policy may suppress warnings".to_owned(),
        ));
    }
    if baseline_record.producer_policy.edition != live_policy.edition
        || !baseline_record
            .producer_policy
            .lint_budgets_match(&live_policy)
    {
        return Err(SkippedReplayError::Fallback(
            "baseline diagnostic replay policy mismatch".to_owned(),
        ));
    }

    let root = &incremental.spec.package_root;
    let mut skipped_sources = BTreeSet::new();
    let mut skipped_live_sources = BTreeMap::new();
    let mut all_modules = BTreeMap::new();

    for node in incremental.nodes.values() {
        let (path, is_skipped, scoped_policies) = match node {
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => (&skipped.path, true, None),
            IncrementalPackageNode::Analyzed(analyzed) => (
                &analyzed.path,
                false,
                Some(&analyzed.analysis.scoped_policies),
            ),
        };
        let Ok(rel_path) = path.strip_prefix(root) else {
            return Err(SkippedReplayError::Fallback(
                "incremental module path escapes package root".to_owned(),
            ));
        };
        let rel = rel_path.to_string_lossy().replace('\\', "/");
        let source_text = std::fs::read_to_string(path).map_err(|err| {
            SkippedReplayError::Fallback(format!(
                "cannot read `{rel}` for diagnostic replay: {err}"
            ))
        })?;
        if is_skipped {
            let Some(base_state) = baseline_record.modules.get(&rel) else {
                return Err(SkippedReplayError::Fallback(format!(
                    "baseline diagnostic replay missing skipped module `{rel}`"
                )));
            };
            skipped_sources.insert(rel.clone());
            skipped_live_sources.insert(rel.clone(), source_text);
            all_modules.insert(rel, base_state.clone());
        } else {
            let recorded_scopes: Vec<RecordedScopedPolicy> = scoped_policies
                .into_iter()
                .flatten()
                .map(RecordedScopedPolicy::from_semantic)
                .collect();
            if recorded_scopes
                .iter()
                .any(|scope| scope.level == RecordedDirectiveLevel::Allow)
            {
                return Err(SkippedReplayError::Fallback(format!(
                    "fresh module `{rel}` introduces scoped allow directive"
                )));
            }
            let has_deprecated_decls = source_text.contains("@ faber deprecated");
            let deprecation = RecordedDeprecationState::build(
                &live_policy.edition,
                Vec::new(),
                has_deprecated_decls,
            );
            all_modules.insert(
                rel.clone(),
                ModuleDiagnosticState {
                    source_path: rel,
                    source_sha256: Sha256Hex::of_bytes(source_text.as_bytes()),
                    scoped_policies: recorded_scopes,
                    deprecation,
                },
            );
        }
    }

    // Refuse fail-closed if any baseline diagnostic lacks single-module attribution.
    let mut skipped_facts = Vec::new();
    let mut skipped_modules_map = BTreeMap::new();
    for rel in &skipped_sources {
        if let Some(state) = all_modules.get(rel) {
            skipped_modules_map.insert(rel.clone(), state.clone());
        }
    }
    for fact in &baseline_record.diagnostics {
        let Some(source_path) = &fact.source_path else {
            return Err(SkippedReplayError::Fallback(
                "baseline diagnostic lacks module attribution".to_owned(),
            ));
        };
        if skipped_sources.contains(source_path) {
            let mut reindexed = fact.clone();
            reindexed.order_index = u32::try_from(skipped_facts.len()).map_err(|_| {
                SkippedReplayError::Fallback("diagnostic replay index overflow".to_owned())
            })?;
            skipped_facts.push(reindexed);
        }
    }
    if skipped_facts.is_empty() {
        return Ok((Vec::new(), None));
    }

    let skipped_record = DiagnosticReplayRecord::build(
        baseline_record.producer_policy.clone(),
        baseline_record.policy_scope_mode,
        true,
        0,
        skipped_modules_map,
        ProviderFailureState::clean(),
        skipped_facts.clone(),
    )
    .map_err(|err| SkippedReplayError::Fallback(err.to_string()))?;

    let clean_failures = ProviderFailureState::clean();
    let request = DiagnosticReplayRequest {
        live_policy: &live_policy,
        live_sources: &skipped_live_sources,
        live_provider_failures: &clean_failures,
        live_deprecation_states: None,
        live_scoped_policies: None,
        require_fix_preservation: true,
    };
    let (rendered_plain, has_errors) =
        match replay_diagnostics_for_hit(&skipped_record, &request, locale_pack) {
            DiagnosticReplayOutcome::Hit(hit) => {
                let rendered: Vec<String> = if locale_pack.is_some() {
                    hit.rendered.into_iter().map(|r| r.plain).collect()
                } else {
                    hit.diagnostics
                        .iter()
                        .map(radix::module::diagnostics::render_plain)
                        .collect()
                };
                (rendered, hit.has_errors)
            }
            DiagnosticReplayOutcome::Miss(reasons) => {
                let reason = reasons.first().map_or_else(
                    || "diagnostic replay mismatch".to_owned(),
                    ToString::to_string,
                );
                return Err(SkippedReplayError::Fallback(reason));
            }
        };
    if has_errors {
        return Err(SkippedReplayError::PromotedError(Failure::new(
            faber_cli::exit_status::DATA_ERROR,
            rendered_plain.join("\n"),
        )));
    }

    let updated_record = DiagnosticReplayRecord::build(
        live_policy,
        baseline_record.policy_scope_mode,
        true,
        0,
        all_modules,
        ProviderFailureState::clean(),
        skipped_facts,
    )
    .map_err(|err| SkippedReplayError::Fallback(err.to_string()))?;
    Ok((rendered_plain, Some(updated_record)))
}

/// Evaluate the G5 fail-closed combined eligibility gate over live driver state and any
/// attached G1–G4 subsystem verdicts.
#[cfg(feature = "hir-fhir")]
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_driver_g5_gate(
    has_errors: bool,
    has_warnings: bool,
    untracked_dependency: bool,
    mode_changed: bool,
    comptime: Option<&radix::program::ir_cache::ComptimeReuseVerdict>,
    template: Option<&radix::program::ir_cache::TemplateReuseVerdict>,
    device_demand: Option<&radix::program::ir_cache::DeviceDemandReuseVerdict>,
    diagnostic_replay: Option<&radix::program::ir_cache::DiagnosticReplayEligibility>,
) -> CombinedDecision {
    evaluate_combined_eligibility(&CombinedInputs {
        comptime,
        downstream_fold: None,
        template,
        device_demand,
        diagnostic_replay,
        warning_bearing: has_warnings,
        untracked_dependency,
        provider_deleted: false,
        intermediate_error_active: has_errors,
        mode_changed,
    })
}

/// Core v1 non-device routes (`D5`/`F1`/`F2`/`F6`) pass no G1–G4 subsystem verdicts when clean.
/// Permit the decision only if it is [`CombinedDecision::Reuse`] or if its sole miss reason is
/// [`CombinedMissReason::NoPositiveReuseEvidence`]; every other miss or invalidation fails closed.
#[cfg(feature = "hir-fhir")]
pub(super) fn is_gate_clear_for_core_v1(decision: &CombinedDecision) -> bool {
    match decision {
        CombinedDecision::Reuse { .. } => true,
        CombinedDecision::ConservativeMiss { reasons } => {
            reasons.as_slice() == [CombinedMissReason::NoPositiveReuseEvidence]
        }
        CombinedDecision::Invalidate { .. } => false,
    }
}

#[cfg(test)]
#[path = "ir_cache_driver_test.rs"]
mod ir_cache_driver_test;
