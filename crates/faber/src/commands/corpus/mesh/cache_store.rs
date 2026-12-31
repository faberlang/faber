//! `V2Store` metadata schema, blob serialization, reconstruction, and atomic commit helpers.

use super::cache_snapshot::{capture_snapshot, pkg_id};
use super::{CacheMissReason, CacheProfile};
use radix::program::analyze::AnalyzedProgram;
use radix::program::analyze::analyze_carried_package::{
    LocalPackageSnapshot, MultiProviderPackageSnapshot, QualifiedProviderEvidence,
    decode_local_package_snapshot, decode_multi_provider_package_snapshot,
    reconstruct_local_package_with_manifest_identity, reconstruct_multi_provider_package,
};
use radix::program::ir_cache::{
    ArtifactTier, BlobReadOutcome, DerivationKey, EntryMetadata, FileStateDigest,
    FrontendSkipBaseline, FrontendSkipBaselineModule, FrontendSkipLibraryFacts,
    FrontendSkipModuleEvidence, GenerationManifest, HirInitMode, LogicalModuleId,
    ModuleArtifactRecord, PackageInputFingerprint, PackageInstanceId, PayloadDigest,
    PayloadEncoding, ProviderCarriageMode, Sha256Hex, TierPolicy, TierProfile,
    TransportReuseEvidence, V2HeadRoute, V2SnapshotView, V2Store,
};
use radix::program::library::LibraryInterfaceCache;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

const CACHE_META_SCHEMA: u32 = 1;
const SNAPSHOT_SLOT: &str = "snapshot.bfab";
const META_SLOT: &str = "meta.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CacheMeta {
    schema: u32,
    pub(super) package_id: PackageInstanceId,
    pub(super) package_root: String,
    policy_digest: Sha256Hex,
    diag_policy_digest: Sha256Hex,
    pub(super) manifest_digest: Option<String>,
    #[serde(default)]
    pub(super) manifest_backed: bool,
    pub(super) providers: BTreeMap<String, QualifiedProviderEvidence>,
    pub(super) multi_provider: bool,
    pub(super) baseline: Option<BaselineWire>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BaselineModWire {
    evidence: FrontendSkipModuleEvidence,
    transport_reuse: TransportReuseEvidence,
    artifact: ModuleArtifactRecord,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BaselineWire {
    pub(super) input_fingerprint: PackageInputFingerprint,
    policy_digest: Sha256Hex,
    encoding: PayloadEncoding,
    hir_schema_version: u32,
    wire_shape_hash: u64,
    host_float_widen: bool,
    carriage_mode: ProviderCarriageMode,
    supports_rational: bool,
    rational_checked: bool,
    pub(super) modules: BTreeMap<String, BaselineModWire>,
    library_facts: FrontendSkipLibraryFacts,
}

impl BaselineWire {
    pub(super) fn from_baseline(b: &FrontendSkipBaseline) -> Self {
        let modules = b
            .modules
            .iter()
            .map(|(k, m)| {
                (
                    k.clone(),
                    BaselineModWire {
                        evidence: m.evidence.clone(),
                        transport_reuse: m.transport_reuse.clone(),
                        artifact: m.artifact.clone(),
                    },
                )
            })
            .collect();
        Self {
            input_fingerprint: b.input_fingerprint.clone(),
            policy_digest: b.policy_digest.clone(),
            encoding: b.encoding,
            hir_schema_version: b.hir_schema_version,
            wire_shape_hash: b.wire_shape_hash,
            host_float_widen: b.host_float_widen,
            carriage_mode: b.carriage_mode,
            supports_rational: b.supports_rational,
            rational_checked: b.rational_checked,
            modules,
            library_facts: b.library_facts.clone(),
        }
    }

    pub(super) fn into_baseline(self) -> FrontendSkipBaseline {
        let modules = self
            .modules
            .into_iter()
            .map(|(k, m)| {
                (
                    k,
                    FrontendSkipBaselineModule {
                        evidence: m.evidence,
                        transport_reuse: m.transport_reuse,
                        artifact: m.artifact,
                    },
                )
            })
            .collect();
        FrontendSkipBaseline {
            input_fingerprint: self.input_fingerprint,
            policy_digest: self.policy_digest,
            encoding: self.encoding,
            hir_schema_version: self.hir_schema_version,
            wire_shape_hash: self.wire_shape_hash,
            host_float_widen: self.host_float_widen,
            carriage_mode: self.carriage_mode,
            supports_rational: self.supports_rational,
            rational_checked: self.rational_checked,
            modules,
            library_facts: self.library_facts,
            template_deps: None,
        }
    }
}

pub(super) enum Snapshot {
    Local(LocalPackageSnapshot),
    Multi(MultiProviderPackageSnapshot),
}

fn read_slot(view: &V2SnapshotView<'_>, slot: &str) -> Result<Vec<u8>, CacheMissReason> {
    let rec = view
        .manifest()
        .artifacts
        .iter()
        .find(|a| a.display_name.as_deref() == Some(slot))
        .ok_or_else(|| CacheMissReason::CorruptEntry {
            detail: format!("missing `{slot}`"),
        })?;
    match view
        .read_artifact(rec)
        .map_err(|e| CacheMissReason::CorruptEntry {
            detail: e.to_string(),
        })? {
        BlobReadOutcome::Hit(bytes) => Ok(bytes),
        BlobReadOutcome::Miss(r) => Err(CacheMissReason::CorruptEntry {
            detail: format!("blob `{slot}` miss: {r:?}"),
        }),
    }
}

pub(super) fn read_meta(
    view: &V2SnapshotView<'_>,
    diag_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<CacheMeta, CacheMissReason> {
    let meta: CacheMeta = serde_json::from_slice(&read_slot(view, META_SLOT)?).map_err(|e| {
        CacheMissReason::CorruptEntry {
            detail: e.to_string(),
        }
    })?;
    if meta.schema != CACHE_META_SCHEMA {
        return Err(CacheMissReason::CorruptEntry {
            detail: format!("schema {} != {CACHE_META_SCHEMA}", meta.schema),
        });
    }
    if &meta.diag_policy_digest != diag_digest {
        return Err(CacheMissReason::DiagnosticPolicyChanged);
    }
    if &meta.policy_digest != policy_digest {
        return Err(CacheMissReason::PolicyMismatch {
            detail: "policy changed".to_owned(),
        });
    }
    Ok(meta)
}

pub(super) fn read_snapshot(
    view: &V2SnapshotView<'_>,
    multi: bool,
) -> Result<Snapshot, CacheMissReason> {
    let bytes = read_slot(view, SNAPSHOT_SLOT)?;
    if multi {
        decode_multi_provider_package_snapshot(&bytes).map(Snapshot::Multi)
    } else {
        decode_local_package_snapshot(&bytes).map(Snapshot::Local)
    }
    .map_err(|d| CacheMissReason::CorruptEntry {
        detail: format!("snapshot decode: {d:?}"),
    })
}

pub(super) fn reconstruct(
    snap: &Snapshot,
    root: &Path,
    profile: &CacheProfile,
    meta: &CacheMeta,
) -> Result<AnalyzedProgram, CacheMissReason> {
    let mut graph = match snap {
        Snapshot::Local(s) => reconstruct_local_package_with_manifest_identity(
            s,
            root,
            profile.encoding,
            meta.manifest_digest.as_deref(),
            None,
        ),
        Snapshot::Multi(s) => reconstruct_multi_provider_package(
            s,
            root,
            profile.encoding,
            &meta.providers,
            meta.manifest_digest.as_deref(),
            None,
        ),
    }
    .map_err(|d| CacheMissReason::CorruptEntry {
        detail: d
            .first()
            .map_or_else(|| "reconstruct failed".to_owned(), |x| x.message.clone()),
    })?;
    graph.spec.manifest_backed = meta.manifest_backed;
    Ok(graph)
}

pub(super) fn make_record(
    pid: &PackageInstanceId,
    slot: &str,
    payload_digest: PayloadDigest,
    profile: &CacheProfile,
) -> Result<ModuleArtifactRecord, String> {
    let module = LogicalModuleId::new(pid.clone(), slot).map_err(|e| format!("logical id: {e}"))?;
    let derivation_key =
        DerivationKey::parse("mesh.corpus", Sha256Hex::of_bytes(slot.as_bytes()).as_str())
            .map_err(|e| format!("derivation key: {e}"))?;
    Ok(ModuleArtifactRecord {
        module,
        display_name: Some(slot.to_owned()),
        tier: ArtifactTier::Hir,
        profile: TierProfile {
            schema_version: radix_hir_fhir::SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::OmitCarried,
            policy: TierPolicy::Hir {
                host_float_widen: profile.host_float_widen,
                init_mode: HirInitMode::Eager,
            },
        },
        derivation_key,
        payload_digest,
        metadata_digest: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn persist_entry(
    store: &V2Store,
    route: &V2HeadRoute,
    entry: &Path,
    program: &AnalyzedProgram,
    lib_cache: &mut LibraryInterfaceCache,
    baseline: Option<BaselineWire>,
    profile: &CacheProfile,
    diag_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<(), String> {
    let manifest_digest =
        baseline
            .as_ref()
            .and_then(|b| match &b.input_fingerprint.manifest_file {
                FileStateDigest::Present { sha256 } if b.input_fingerprint.manifest_backed => {
                    Some(sha256.as_str().to_owned())
                }
                _ => None,
            });
    let (snap_bytes, providers, multi_provider) =
        capture_snapshot(program, lib_cache, manifest_digest.as_deref())?;
    let pid = pkg_id(entry)?;
    let meta = CacheMeta {
        schema: CACHE_META_SCHEMA,
        package_id: pid.clone(),
        package_root: program.spec.package_root.display().to_string(),
        policy_digest: policy_digest.clone(),
        diag_policy_digest: diag_digest.clone(),
        manifest_digest,
        manifest_backed: program.spec.manifest_backed,
        providers,
        multi_provider,
        baseline,
    };
    let meta_bytes = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;
    let lease = store
        .acquire_lifetime_shared_for_write()
        .map_err(|e| e.to_string())?;
    let (snap_d, _) = store
        .publish_blob_bytes_with_lease(&lease, &snap_bytes, PayloadEncoding::Bfab)
        .map_err(|e| e.to_string())?;
    let (meta_d, _) = store
        .publish_blob_bytes_with_lease(&lease, &meta_bytes, PayloadEncoding::Text)
        .map_err(|e| e.to_string())?;
    let artifacts = vec![
        make_record(&pid, SNAPSHOT_SLOT, snap_d, profile)?,
        make_record(&pid, META_SLOT, meta_d, profile)?,
    ];
    let entry_meta = EntryMetadata {
        entry_module: None,
        edition: "balbus".to_owned(),
        package_kind: program.spec.manifest_backed.then(|| "pkg".to_owned()),
    };
    let manifest = GenerationManifest::build(
        pid,
        entry_meta,
        policy_digest.clone(),
        artifacts,
        Vec::new(),
    )
    .map_err(|e| e.to_string())?;
    drop(
        store
            .commit_generation_for_with_lease(&lease, route, &manifest)
            .map_err(|e| e.to_string())?,
    );
    Ok(())
}
