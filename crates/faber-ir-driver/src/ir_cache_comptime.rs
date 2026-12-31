//! Linked compile-time read tracking and G1 invalidation gating for the CLI IR cache (`#601`).
//!
//! Bridges `radix::program::ir_cache::comptime_reads` (`#345`) and
//! `radix::program::ir_cache::invalidation_plan` into `ir_cache_driver` without expanding
//! `ir_cache_driver.rs`:
//!
//! - Exact-hit verification fails closed on any invalid, tampered, or `Incomplete` persisted
//!   [`ComptimeReadManifest`], and re-verifies every recorded `ComptimeEmbeddedInput` (`insere`)
//!   against live disk bytes.
//! - Cold publication marks `untracked_reads_observed` whenever any captured manifest fails
//!   verification or reports [`ComptimeReadValidity::Incomplete`], preventing untracked comptime
//!   packages from ever entering the cache.
//! - Per-module transport reuse builds baseline and current [`PackagePlanSnapshot`]s from
//!   persisted/captured [`ComptimeReadManifest`]s and runs [`plan_invalidation`] before allowing
//!   any module to reuse cached `.fab` bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use radix::program::analyze::{AnalyzedProgram, ModuleId};
use radix::program::ir_cache::{
    ComptimeReadManifest, ComptimeReadValidity, ContractAccessSeam, ContractVisibilityTier,
    DeclarationSummary, DigestFreshness, INVALIDATION_PLAN_SCHEMA_VERSION,
    ImportContractEligibility, InvalidationPlan, LogicalModuleId, PackageInputFingerprint,
    PackageInstanceId, PackageLinkKind, PackagePlanSnapshot, PersistedModuleEntry,
    PersistedPackageAdmissionRecord, PersistedProviderBinding, ProviderCarriageMode,
    ResolvedDependencyEdge, Sha256Hex, SummaryEligibility, UnitKind, UnitSnapshot,
    compute_comptime_summary_digest, plan_invalidation, validate_external_inputs_unchanged,
};

/// Verify every persisted [`ComptimeReadManifest`] before admitting an exact cache hit.
///
/// Fails closed if any manifest fails integrity verification, reports
/// [`ComptimeReadValidity::Incomplete`], or references an embedded input (`insere`) whose live
/// on-disk bytes are missing, unreadable, or modified.
pub(super) fn verify_persisted_comptime_reads_for_exact_hit(
    package_root: &Path,
    modules: &[PersistedModuleEntry],
) -> Result<(), String> {
    for entry in modules {
        let Some(manifest) = &entry.comptime_reads else {
            continue;
        };
        manifest
            .verify()
            .map_err(|detail| format!("invalid comptime_reads for `{}`: {detail}", entry.source))?;
        if let ComptimeReadValidity::Incomplete { reasons } = &manifest.validity {
            let first = reasons
                .first()
                .map_or_else(|| "incomplete reads".to_owned(), ToString::to_string);
            return Err(format!(
                "untracked comptime construct in `{}`: {first}",
                entry.source
            ));
        }
        for embed in &manifest.embedded_inputs {
            let path = Path::new(&embed.path);
            let resolved = if path.is_absolute() {
                path.to_path_buf()
            } else {
                package_root.join(path)
            };
            let bytes = std::fs::read(&resolved).map_err(|err| {
                format!(
                    "cannot read comptime embedded input `{}` for `{}`: {err}",
                    embed.path, entry.source
                )
            })?;
            let actual = Sha256Hex::of_bytes(&bytes);
            if actual != embed.sha256 {
                return Err(format!(
                    "comptime embedded input `{}` changed for `{}`",
                    embed.path, entry.source
                ));
            }
        }
    }
    Ok(())
}

/// Inspect captured manifests for publication gating; returns `Some(detail)` when any manifest
/// fails verification or reports [`ComptimeReadValidity::Incomplete`].
pub(super) fn find_incomplete_comptime_read<'a>(
    manifests: impl IntoIterator<Item = &'a ComptimeReadManifest>,
) -> Option<String> {
    for manifest in manifests {
        if let Err(detail) = manifest.verify() {
            return Some(format!(
                "invalid comptime_reads manifest for `{}`: {detail}",
                manifest.module.source_path
            ));
        }
        if let ComptimeReadValidity::Incomplete { reasons } = &manifest.validity {
            let first = reasons
                .first()
                .map_or_else(|| "incomplete reads".to_owned(), ToString::to_string);
            return Some(format!(
                "untracked comptime read in `{}`: {first}",
                manifest.module.source_path
            ));
        }
    }
    None
}

/// Evaluated G1 invalidation plan gating per-module transport reuse for packages that carry
/// linked compile-time reads in either their baseline generation or live analysis.
pub(super) struct ComptimeBaselinePlan {
    package: PackageInstanceId,
    plan: InvalidationPlan,
    fail_closed_all: bool,
}

impl ComptimeBaselinePlan {
    /// Returns `true` when either `baseline_modules` or `live_manifests` carries any G1
    /// [`ComptimeReadManifest`].
    pub(super) fn is_relevant(
        baseline_modules: &[PersistedModuleEntry],
        live_manifests: &BTreeMap<String, ComptimeReadManifest>,
    ) -> bool {
        !live_manifests.is_empty() || baseline_modules.iter().any(|m| m.comptime_reads.is_some())
    }

    /// Build baseline and current [`PackagePlanSnapshot`]s and run [`plan_invalidation`].
    ///
    /// Any invalid/incomplete manifest, unreadable source file, or drifted external input forces
    /// fail-closed misses (`0` false hits).
    pub(super) fn evaluate(
        baseline: &PersistedPackageAdmissionRecord,
        live_input: Option<&PackageInputFingerprint>,
        program: &AnalyzedProgram,
        live_manifests: &BTreeMap<String, ComptimeReadManifest>,
        relative_source: impl Fn(&Path) -> Option<String>,
    ) -> Self {
        let package = baseline.exact_key.package.clone();
        let package_root = &program.spec.package_root;
        let fail_closed_incomplete = find_incomplete_comptime_read(
            baseline
                .manifest_metadata
                .modules
                .iter()
                .filter_map(|m| m.comptime_reads.as_ref())
                .chain(live_manifests.values()),
        )
        .is_some();

        let external_inputs_unchanged = live_input.is_some_and(|live| {
            validate_external_inputs_unchanged(&baseline.input_fingerprint, live, package_root)
                .is_ok()
        });

        let mut source_by_id: BTreeMap<&ModuleId, String> = BTreeMap::new();
        for (id, node) in &program.nodes {
            if let Some(rel) = relative_source(&node.path) {
                source_by_id.insert(id, rel);
            }
        }

        let base_entries: BTreeMap<&str, &PersistedModuleEntry> = baseline
            .manifest_metadata
            .modules
            .iter()
            .map(|entry| (entry.source.as_str(), entry))
            .collect();

        let mut base_links_by_source: BTreeMap<&str, BTreeMap<String, String>> = BTreeMap::new();
        for link in &baseline.manifest_metadata.links {
            if link.kind == PackageLinkKind::Local {
                base_links_by_source
                    .entry(link.from_module.source_path.as_str())
                    .or_default()
                    .insert(link.binding.clone(), link.target_module.source_path.clone());
            }
        }

        let mut cur_units: BTreeMap<LogicalModuleId, UnitSnapshot> = BTreeMap::new();
        let mut cur_meta_by_source: BTreeMap<String, CurUnitMeta> = BTreeMap::new();
        let mut unmapped_node = false;

        for (id, node) in &program.nodes {
            let Some(source) = source_by_id.get(id).cloned() else {
                unmapped_node = true;
                continue;
            };
            let Ok(logical) = LogicalModuleId::new(package.clone(), source.as_str()) else {
                unmapped_node = true;
                continue;
            };
            let source_digest = std::fs::read(&node.path)
                .ok()
                .map(|bytes| Sha256Hex::of_bytes(&bytes));
            let comptime_manifest = live_manifests.get(&source).cloned();
            let (semantic_freshness, summary_eligibility) = compute_live_summary_facts(
                &logical,
                &node.file_interface,
                comptime_manifest.as_ref(),
            );

            let mut local_edges = BTreeMap::new();
            let mut dependencies = Vec::new();
            for (binding, target_id) in program.imports.local_edges(id) {
                if let Some(target_source) = source_by_id.get(target_id)
                    && let Ok(target_logical) =
                        LogicalModuleId::new(package.clone(), target_source.as_str())
                {
                    local_edges.insert(binding.clone(), target_source.clone());
                    dependencies.push(ResolvedDependencyEdge {
                        binding: binding.clone(),
                        target: target_logical,
                        access_seam: ContractAccessSeam::SamePackage,
                        embedded_payload: false,
                    });
                }
            }
            dependencies.sort();
            dependencies.dedup();

            let mut external_providers: Vec<PersistedProviderBinding> = node
                .expanded_library_imports
                .iter()
                .map(|binding| PersistedProviderBinding {
                    binding: binding.binding.clone(),
                    selective: binding.selective,
                    provider: binding.module.package.clone(),
                    module: binding.module.module_path.clone(),
                    visibility: match binding.visibility {
                        radix::module::syntax::Visibility::Private => "private".to_owned(),
                        radix::module::syntax::Visibility::Public => "public".to_owned(),
                    },
                })
                .collect();
            external_providers.sort();

            let mut export_names = node.export_names.clone();
            export_names.sort();
            export_names.dedup();

            let namespace_exports: BTreeMap<String, BTreeMap<String, ContractVisibilityTier>> =
                node.namespace_exports
                    .iter()
                    .map(|(ns, entries)| {
                        let converted = entries
                            .iter()
                            .map(|(name, tier)| {
                                (name.clone(), ContractVisibilityTier::from_semantic(*tier))
                            })
                            .collect();
                        (ns.clone(), converted)
                    })
                    .collect();

            let import_contract_digest =
                synthetic_contract_digest(&local_edges, &external_providers, &namespace_exports);

            cur_meta_by_source.insert(
                source.clone(),
                CurUnitMeta {
                    source_digest: source_digest.clone(),
                    local_edges,
                    external_providers,
                    semantic_freshness: semantic_freshness.clone(),
                    summary_eligibility: summary_eligibility.clone(),
                    export_names: export_names.clone(),
                    has_comptime: comptime_manifest.is_some(),
                },
            );

            cur_units.insert(
                logical.clone(),
                UnitSnapshot {
                    module: logical,
                    kind: UnitKind::LocalModule,
                    source_digest,
                    semantic_freshness,
                    summary_eligibility,
                    import_contract_digest: Some(import_contract_digest),
                    import_contract_eligibility: Some(ImportContractEligibility::Eligible),
                    portable_hir_import_digests: Some(Vec::new()),
                    dependencies,
                    unknown_body_reads: Vec::new(),
                    comptime_reads: comptime_manifest,
                    export_names,
                    namespace_exports,
                    space_bodies_digest: None,
                },
            );
        }

        // Seed deterministic baseline semantic digests strictly for unchanged non-comptime
        // modules whose external inputs, source bytes, import edges, and upstream dependencies
        // are all proven unchanged.
        let seeded_freshness = compute_seeded_baseline_freshness(
            baseline,
            &base_entries,
            &base_links_by_source,
            &cur_meta_by_source,
            external_inputs_unchanged && !fail_closed_incomplete && !unmapped_node,
        );

        let mut base_units: BTreeMap<LogicalModuleId, UnitSnapshot> = BTreeMap::new();
        for entry in &baseline.manifest_metadata.modules {
            let Ok(logical) = LogicalModuleId::new(package.clone(), entry.source.as_str()) else {
                continue;
            };
            let source_digest = baseline
                .input_fingerprint
                .source_files
                .get(&entry.source)
                .cloned();
            let local_edges = base_links_by_source
                .get(entry.source.as_str())
                .cloned()
                .unwrap_or_default();
            let mut dependencies = Vec::new();
            for (binding, target_source) in &local_edges {
                if let Ok(target_logical) =
                    LogicalModuleId::new(package.clone(), target_source.as_str())
                {
                    dependencies.push(ResolvedDependencyEdge {
                        binding: binding.clone(),
                        target: target_logical,
                        access_seam: ContractAccessSeam::SamePackage,
                        embedded_payload: false,
                    });
                }
            }
            dependencies.sort();
            dependencies.dedup();

            let mut sorted_providers = entry.providers.clone();
            sorted_providers.sort();

            let (semantic_freshness, summary_eligibility) = if let Some(manifest) =
                &entry.comptime_reads
            {
                let freshness = manifest.republished_summary_digest.clone().map_or_else(
                        || {
                            DigestFreshness::Unprovable(
                                radix::program::ir_cache::UnprovableFreshnessReason::UnavailableMetadata {
                                    export_name: entry.source.clone(),
                                    field: "republished_summary_digest".to_owned(),
                                },
                            )
                        },
                        DigestFreshness::Provable,
                    );
                (freshness, SummaryEligibility::SelfContained)
            } else if let Some(skip) = &entry.frontend_skip {
                (
                    DigestFreshness::Provable(skip.semantic_digest.clone()),
                    SummaryEligibility::SelfContained,
                )
            } else if let Some(seeded) = seeded_freshness.get(entry.source.as_str()) {
                (seeded.clone(), SummaryEligibility::SelfContained)
            } else {
                (
                    DigestFreshness::Unprovable(
                        radix::program::ir_cache::UnprovableFreshnessReason::UnavailableMetadata {
                            export_name: entry.source.clone(),
                            field: "baseline_summary_digest".to_owned(),
                        },
                    ),
                    SummaryEligibility::SelfContained,
                )
            };

            let export_names = entry
                .frontend_skip
                .as_ref()
                .map(|skip| skip.export_names.clone())
                .or_else(|| {
                    cur_meta_by_source
                        .get(entry.source.as_str())
                        .filter(|cur| {
                            cur.source_digest.is_some()
                                && cur.source_digest == source_digest
                                && external_inputs_unchanged
                        })
                        .map(|cur| cur.export_names.clone())
                })
                .unwrap_or_default();

            let cur_ns = cur_units
                .get(&logical)
                .map(|u| u.namespace_exports.clone())
                .unwrap_or_default();
            let import_contract_digest =
                synthetic_contract_digest(&local_edges, &sorted_providers, &cur_ns);

            base_units.insert(
                logical.clone(),
                UnitSnapshot {
                    module: logical,
                    kind: UnitKind::LocalModule,
                    source_digest,
                    semantic_freshness,
                    summary_eligibility,
                    import_contract_digest: Some(import_contract_digest),
                    import_contract_eligibility: Some(ImportContractEligibility::Eligible),
                    portable_hir_import_digests: Some(Vec::new()),
                    dependencies,
                    unknown_body_reads: Vec::new(),
                    comptime_reads: entry.comptime_reads.clone(),
                    export_names,
                    namespace_exports: cur_ns,
                    space_bodies_digest: None,
                },
            );
        }

        let base_snap = PackagePlanSnapshot {
            schema_version: INVALIDATION_PLAN_SCHEMA_VERSION,
            package: package.clone(),
            carriage_mode: ProviderCarriageMode::OmitCarried,
            policy_fingerprint_digest: Some(baseline.policy.digest.clone()),
            input_fingerprint: None,
            units: base_units,
            cycle_errors: Vec::new(),
            unsupported_package_seams: Vec::new(),
        };
        let cur_snap = PackagePlanSnapshot {
            schema_version: INVALIDATION_PLAN_SCHEMA_VERSION,
            package: package.clone(),
            carriage_mode: ProviderCarriageMode::OmitCarried,
            policy_fingerprint_digest: Some(baseline.policy.digest.clone()),
            input_fingerprint: None,
            units: cur_units,
            cycle_errors: Vec::new(),
            unsupported_package_seams: Vec::new(),
        };

        let plan = plan_invalidation(Some(&base_snap), &cur_snap);
        Self {
            package,
            plan,
            fail_closed_all: fail_closed_incomplete || !external_inputs_unchanged || unmapped_node,
        }
    }

    /// Returns `true` only when the invalidation plan permits reusing `source_path`'s cached
    /// transport bytes.
    pub(super) fn can_reuse_module(&self, source_path: &str) -> bool {
        if self.fail_closed_all {
            return false;
        }
        let Ok(logical) = LogicalModuleId::new(self.package.clone(), source_path) else {
            return false;
        };
        self.plan
            .units
            .get(&logical)
            .is_some_and(|unit| unit.transport_serialization.is_hit())
    }
}

struct CurUnitMeta {
    source_digest: Option<Sha256Hex>,
    local_edges: BTreeMap<String, String>,
    external_providers: Vec<PersistedProviderBinding>,
    semantic_freshness: DigestFreshness,
    summary_eligibility: SummaryEligibility,
    export_names: Vec<String>,
    has_comptime: bool,
}

fn compute_live_summary_facts(
    logical: &LogicalModuleId,
    file_interface: &radix::module::file_interface::FileInterface,
    comptime_manifest: Option<&ComptimeReadManifest>,
) -> (DigestFreshness, SummaryEligibility) {
    if let Some(manifest) = comptime_manifest {
        let freshness = manifest.republished_summary_digest.clone().map_or_else(
            || {
                DigestFreshness::Unprovable(
                    radix::program::ir_cache::UnprovableFreshnessReason::UnavailableMetadata {
                        export_name: logical.source_path.clone(),
                        field: "republished_summary_digest".to_owned(),
                    },
                )
            },
            DigestFreshness::Provable,
        );
        return (freshness, SummaryEligibility::SelfContained);
    }
    let Ok(summary) = DeclarationSummary::from_file_interface(logical.clone(), file_interface)
    else {
        return (
            DigestFreshness::Unprovable(
                radix::program::ir_cache::UnprovableFreshnessReason::InvalidSummary {
                    detail: format!("cannot summarize `{}`", logical.source_path),
                },
            ),
            SummaryEligibility::SelfContained,
        );
    };
    let eligibility = match &summary.eligibility {
        SummaryEligibility::RequiresLiveProvider { reasons }
            if reasons.iter().all(|reason| {
                matches!(
                    reason,
                    radix::program::ir_cache::LiveProviderRequirement::DeviceSourceBodies
                        | radix::program::ir_cache::LiveProviderRequirement::EligibilityProofBody {
                            proof: radix::program::ir_cache::SummaryEligibilityProof::PureStaticV1,
                            ..
                        }
                )
            }) =>
        {
            SummaryEligibility::SelfContained
        }
        other => other.clone(),
    };
    let freshness = compute_comptime_summary_digest(&summary);
    (freshness, eligibility)
}

fn compute_seeded_baseline_freshness(
    baseline: &PersistedPackageAdmissionRecord,
    base_entries: &BTreeMap<&str, &PersistedModuleEntry>,
    base_links_by_source: &BTreeMap<&str, BTreeMap<String, String>>,
    cur_meta_by_source: &BTreeMap<String, CurUnitMeta>,
    allowed: bool,
) -> BTreeMap<String, DigestFreshness> {
    if !allowed {
        return BTreeMap::new();
    }
    // Fixed-point propagation: a non-comptime module with identical source, imports, and
    // unchanged upstream providers preserves its semantic digest by determinism.
    let mut unchanged: BTreeSet<String> = BTreeSet::new();
    let mut seeded: BTreeMap<String, DigestFreshness> = BTreeMap::new();

    for entry in &baseline.manifest_metadata.modules {
        if let Some(manifest) = &entry.comptime_reads
            && manifest.is_complete()
            && manifest.republished_summary_digest.is_some()
            && let Some(cur) = cur_meta_by_source.get(entry.source.as_str())
            && cur.semantic_freshness.digest() == manifest.republished_summary_digest.as_ref()
        {
            unchanged.insert(entry.source.clone());
        }
    }

    loop {
        let mut progressed = false;
        for (source, cur) in cur_meta_by_source {
            if unchanged.contains(source) || cur.has_comptime {
                continue;
            }
            let Some(entry) = base_entries.get(source.as_str()) else {
                continue;
            };
            if entry.comptime_reads.is_some() {
                continue;
            }
            let base_src = baseline.input_fingerprint.source_files.get(source);
            if base_src.is_none() || base_src != cur.source_digest.as_ref() {
                continue;
            }
            let base_edges = base_links_by_source.get(source.as_str());
            let edges_match = match base_edges {
                Some(edges) => edges == &cur.local_edges,
                None => cur.local_edges.is_empty(),
            };
            if !edges_match {
                continue;
            }
            let mut base_providers = entry.providers.clone();
            base_providers.sort();
            if base_providers != cur.external_providers {
                continue;
            }
            if !cur.summary_eligibility.is_self_contained() || !cur.semantic_freshness.is_provable()
            {
                continue;
            }
            let deps_unchanged = cur
                .local_edges
                .values()
                .all(|target| unchanged.contains(target));
            if !deps_unchanged {
                continue;
            }
            unchanged.insert(source.clone());
            seeded.insert(source.clone(), cur.semantic_freshness.clone());
            progressed = true;
        }
        if !progressed {
            break;
        }
    }

    seeded
}

fn push_len_prefixed_str(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u64).to_be_bytes());
    buf.extend_from_slice(value.as_bytes());
}

fn synthetic_contract_digest(
    local_edges: &BTreeMap<String, String>,
    external_providers: &[PersistedProviderBinding],
    namespace_exports: &BTreeMap<String, BTreeMap<String, ContractVisibilityTier>>,
) -> Sha256Hex {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"faber.ir-cache.comptime-plan.contract.v1\0");
    buf.extend_from_slice(&(local_edges.len() as u64).to_be_bytes());
    for (binding, target) in local_edges {
        push_len_prefixed_str(&mut buf, binding);
        push_len_prefixed_str(&mut buf, target);
    }
    buf.extend_from_slice(&(external_providers.len() as u64).to_be_bytes());
    for provider in external_providers {
        push_len_prefixed_str(&mut buf, &provider.binding);
        buf.push(u8::from(provider.selective));
        push_len_prefixed_str(&mut buf, &provider.provider);
        buf.extend_from_slice(&(provider.module.len() as u64).to_be_bytes());
        for segment in &provider.module {
            push_len_prefixed_str(&mut buf, segment);
        }
        push_len_prefixed_str(&mut buf, &provider.visibility);
    }
    buf.extend_from_slice(&(namespace_exports.len() as u64).to_be_bytes());
    for (ns, entries) in namespace_exports {
        push_len_prefixed_str(&mut buf, ns);
        buf.extend_from_slice(&(entries.len() as u64).to_be_bytes());
        for (name, tier) in entries {
            push_len_prefixed_str(&mut buf, name);
            push_len_prefixed_str(&mut buf, &format!("{tier:?}"));
        }
    }
    Sha256Hex::of_bytes(&buf)
}
