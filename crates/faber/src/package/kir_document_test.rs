//! Integration tests for `PackageKirCache` wiring inside `kir_document::emit_documents` (#613).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use radix::module::diagnostics::DiagnosticId;
use radix::module::driver::{Config, DeviceMode};
use radix::program::ir_cache::{
    ArtifactTier, CacheControlMode, GenerationStore, ManagedCache,
    PACKAGE_KIR_DEFAULT_DEVICE_DOCUMENT, PACKAGE_KIR_DOCUMENT_HEADER,
    PACKAGE_KIR_METADATA_DISPLAY_NAME, PackageKirCacheRecord, PackageKirComputeOutcome,
    PackageKirMissReason, PackageKirValidationMode, PayloadDigest, PayloadEncoding,
    STORE_V2_RELATIVE_ROOT, SUPPORTED_KIR_PROFILES, StorageBudget, StoreFaultPolicy, V2HeadRoute,
};

use super::{emit_documents, emit_documents_with_cache_mode};

const HELPER_SOURCE_V1: &str =
    "@ public\nfn shared_scale(f32 hi) \u{2192} f32 \u{2234} (hi * hi) / hi\n";

const MAIN_HOST_ONLY: &str = "\
+++ toml
locale = \"en\"
+++ faber

import from \"./helpers\" let helpers

@ public
kernel fill<size N>(mut tensor<f32, [N]> out) \u{2192} void {
    for from out at [i] thread lane let old {
        out[[i]] \u{2190} ((i + 1) \u{21a6} f32)
    }
}

main {
    let f32 hi \u{2190} 1.0e20
    let f32 ? \u{2190} helpers.shared_scale(hi)
    let size N \u{2190} 4
    mut tensor<f32, [size N]> out \u{2190} tf32[size N] {}
    fill(mut out)
    let f32 ? \u{2190} out[[0]]
}
";

const MAIN_WITH_DEVICE_CALLER: &str = "\
+++ toml
locale = \"en\"
+++ faber

import from \"./helpers\" let helpers

@ public
kernel fill<size N>(mut tensor<f32, [N]> out) \u{2192} void {
    for from out at [i] thread lane let old {
        out[[i]] \u{2190} ((i + 1) \u{21a6} f32)
    }
}

main {
    let f32 hi \u{2190} 1.0e20
    let f32 ? \u{2190} helpers.shared_scale(hi)
    do eligible {
        let f32 ? \u{2190} helpers.shared_scale(hi)
    }
    let size N \u{2190} 4
    mut tensor<f32, [size N]> out \u{2190} tf32[size N] {}
    fill(mut out)
    let f32 ? \u{2190} out[[0]]
}
";

const MAIN_WITH_KERNEL_ONLY: &str = "\
+++ toml
locale = \"en\"
+++ faber

@ public
kernel fill(tensor<i32, [2]> a, mut tensor<i32, [2]> out) \u{2192} void {
    for from a at [i] thread lane let x {
        out[[i]] \u{2190} x
    }
}
";

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(path, content).expect("write file");
}

fn write_package(root: &Path, name: &str, files: &[(&str, &str)]) {
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n[locale]\nlocale = \"en\"\n"
    );
    write_file(&root.join("faber.toml"), &manifest);
    for (rel, body) in files {
        write_file(&root.join(rel), body);
    }
}

fn base_config() -> Config {
    let (config, _) = crate::package::product_locale_base()
        .with_target(radix::module::codegen::Target::MirStepper)
        .pipe_with_en_pack();
    config
}

trait ConfigTestExt: Sized {
    fn pipe_with_en_pack(self) -> (Self, ());
}

impl ConfigTestExt for Config {
    fn pipe_with_en_pack(self) -> (Self, ()) {
        let pack =
            crate::package::embedded_conversion_locale_pack(crate::package::DEFAULT_CODE_LOCALE)
                .expect("embedded en locale pack");
        (self.with_locale_pack(pack), ())
    }
}

fn decode_and_assert_profile(doc: &str, profile: &str) {
    let body = doc
        .strip_prefix(PACKAGE_KIR_DOCUMENT_HEADER)
        .and_then(|rest| rest.strip_suffix('\n'))
        .expect("IR-only header and trailing newline");
    let programs = radix_kir::program_codec::decode_programs(body).expect("decode KIR collection");
    assert!(!programs.is_empty(), "{profile}: empty KIR collection");
    let expected = radix_kir::Target::builtin(&radix_kir::target::TargetId::new(profile))
        .expect("built-in target");
    for (_, target) in &programs {
        assert_eq!(target, &expected, "{profile}: target descriptor mismatch");
    }
}

fn store_root(pkg_root: &Path) -> std::path::PathBuf {
    pkg_root.join(STORE_V2_RELATIVE_ROOT)
}

#[test]
fn opt_out_and_bypass_leave_store_untouched_and_ignore_cached_entries() {
    let work = tempfile::tempdir().expect("tempdir");
    write_package(
        work.path(),
        "opt_out_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    let (cold, outcome) =
        emit_documents_with_cache_mode(&config, &entry, "metal", None).expect("cold emit");
    assert!(outcome.is_none());
    assert!(!store_root(work.path()).exists());
    decode_and_assert_profile(&cold, "metal");

    let (bypassed, bypass_outcome) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Bypass))
            .expect("bypass emit");
    assert!(bypass_outcome.is_none());
    assert!(!store_root(work.path()).exists());
    assert_eq!(bypassed, cold);

    let (cached, first_outcome) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("enabled emit");
    assert!(matches!(
        first_outcome,
        Some(PackageKirComputeOutcome::Recomputed {
            miss_reason: PackageKirMissReason::NoGeneration,
            persisted: true,
            ..
        })
    ));
    assert!(store_root(work.path()).exists());
    assert_eq!(cached, cold);

    // Bypass ignores the populated cache store.
    let (bypassed_after, outcome_after) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Bypass))
            .expect("bypass emit with populated cache");
    assert!(outcome_after.is_none());
    assert_eq!(bypassed_after, cold);
}

#[test]
fn repeat_enabled_emit_hits_package_kir_cache_with_identical_bytes() {
    let work = tempfile::tempdir().expect("tempdir");
    write_package(
        work.path(),
        "repeat_hit_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    let (first_doc, first_outcome) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("first emit");
    let first_outcome = first_outcome.expect("cache outcome expected");
    assert!(!first_outcome.is_hit());
    assert_eq!(
        first_outcome.miss_reason(),
        Some(&PackageKirMissReason::NoGeneration)
    );
    assert_eq!(
        first_outcome.associations().device_document,
        PACKAGE_KIR_DEFAULT_DEVICE_DOCUMENT
    );
    assert_eq!(first_outcome.associations().associated_modules.len(), 2);
    assert_eq!(
        first_outcome.admission().validation_mode,
        PackageKirValidationMode::HardwareFreeValidation
    );
    assert!(
        !first_outcome
            .admission()
            .validation_mode
            .executes_on_device()
    );
    decode_and_assert_profile(&first_doc, "metal");

    let (second_doc, second_outcome) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("second emit");
    let second_outcome = second_outcome.expect("cache outcome expected");
    assert!(second_outcome.is_hit());
    assert_eq!(second_doc, first_doc);
    assert_eq!(second_outcome.associations(), first_outcome.associations());
    assert_eq!(
        second_outcome.admission().validation_mode,
        PackageKirValidationMode::HardwareFreeValidation
    );
}

#[test]
fn caller_driven_device_demand_change_invalidates_and_restores_cleanly() {
    let work = tempfile::tempdir().expect("tempdir");
    let entry = work.path().join("src/main.fab");
    let helper_path = work.path().join("src/helpers.fab");
    let config = base_config();

    write_package(
        work.path(),
        "demand_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_HOST_ONLY),
        ],
    );
    let helper_before = fs::read(&helper_path).expect("helper bytes before");

    let (host_doc, out1) = emit_documents_with_cache_mode(
        &config,
        &entry,
        "cranelift",
        Some(CacheControlMode::Enabled),
    )
    .expect("host-only emit");
    let out1 = out1.expect("cache outcome");
    assert!(!out1.is_hit());
    let key_host = match &out1 {
        PackageKirComputeOutcome::Recomputed { key, .. } => key.digest().clone(),
        PackageKirComputeOutcome::CacheHit(_) => panic!("expected initial miss"),
    };

    // Keep helpers.fab untouched; only add a device caller in main.fab.
    write_file(&entry, MAIN_WITH_DEVICE_CALLER);
    assert_eq!(
        fs::read(&helper_path).expect("helper bytes after"),
        helper_before
    );
    let (dev_doc, out2) = emit_documents_with_cache_mode(
        &config,
        &entry,
        "cranelift",
        Some(CacheControlMode::Enabled),
    )
    .expect("device-caller emit");
    let out2 = out2.expect("cache outcome");
    assert!(!out2.is_hit(), "adding device caller must invalidate cache");
    let key_dev = match &out2 {
        PackageKirComputeOutcome::Recomputed { key, .. } => key.digest().clone(),
        PackageKirComputeOutcome::CacheHit(_) => panic!("expected invalidation miss"),
    };
    assert_ne!(key_host, key_dev);
    decode_and_assert_profile(&host_doc, "cranelift");
    decode_and_assert_profile(&dev_doc, "cranelift");

    // Second run with device caller hits.
    let (dev_doc_repeat, out2_repeat) = emit_documents_with_cache_mode(
        &config,
        &entry,
        "cranelift",
        Some(CacheControlMode::Enabled),
    )
    .expect("repeat device-caller emit");
    assert!(out2_repeat.expect("cache outcome").is_hit());
    assert_eq!(dev_doc_repeat, dev_doc);

    // Removing the device caller misses again (different G3 demand snapshot).
    write_file(&entry, MAIN_HOST_ONLY);
    let (removed_doc, out3) = emit_documents_with_cache_mode(
        &config,
        &entry,
        "cranelift",
        Some(CacheControlMode::Enabled),
    )
    .expect("removed device-caller emit");
    let out3 = out3.expect("cache outcome");
    assert!(
        !out3.is_hit(),
        "removing device caller must invalidate cache"
    );
    let key_removed = match &out3 {
        PackageKirComputeOutcome::Recomputed { key, .. } => key.digest().clone(),
        PackageKirComputeOutcome::CacheHit(_) => panic!("expected invalidation miss"),
    };
    assert_eq!(key_removed, key_host);
    assert_eq!(removed_doc, host_doc);
}

#[test]
fn numerical_and_safety_flag_changes_invalidate_cache_key() {
    let work = tempfile::tempdir().expect("tempdir");
    write_package(
        work.path(),
        "flags_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let entry = work.path().join("src/main.fab");
    let base = base_config();

    let (base_doc, out_base) =
        emit_documents_with_cache_mode(&base, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("base emit");
    let out_base = out_base.expect("cache outcome");
    assert!(!out_base.is_hit());
    let mut keys = BTreeSet::new();
    let PackageKirComputeOutcome::Recomputed { key, .. } = out_base else {
        panic!("expected initial miss");
    };
    keys.insert(key.digest().as_str().to_owned());

    let mut det = base.clone();
    det.deterministic_kernels = !det.deterministic_kernels;
    let mut safe = base.clone();
    safe.deny_kernel_tiers = !safe.deny_kernel_tiers;
    let mut no_fuse = base.clone();
    no_fuse.no_fuse = !no_fuse.no_fuse;
    let mut keep_consts = base.clone();
    keep_consts.keep_authored_constants = !keep_consts.keep_authored_constants;
    let mut eligible = base.clone();
    eligible.device_mode = match base.device_mode {
        DeviceMode::Explicit => DeviceMode::Eligible,
        DeviceMode::Eligible => DeviceMode::Explicit,
    };

    for (label, cfg) in [
        ("deterministic_kernels", det),
        ("deny_kernel_tiers", safe),
        ("no_fuse", no_fuse),
        ("keep_authored_constants", keep_consts),
        ("device_mode", eligible),
    ] {
        let (doc, out) =
            emit_documents_with_cache_mode(&cfg, &entry, "metal", Some(CacheControlMode::Enabled))
                .unwrap_or_else(|diags| panic!("{label}: {diags:?}"));
        let out = out.expect("cache outcome");
        assert!(!out.is_hit(), "{label} change must miss cache");
        let PackageKirComputeOutcome::Recomputed { key, .. } = out else {
            panic!("{label}: expected recomputed");
        };
        assert!(
            keys.insert(key.digest().as_str().to_owned()),
            "{label}: expected distinct cache key"
        );
        decode_and_assert_profile(&doc, "metal");
    }

    // Re-running with the original base config must miss after slot overwrite (or hit if distinct
    // TierProfile slot). Since profile_digest includes all options, every variant lives in its own
    // disjoint TierProfile slot and base must still HIT cleanly!
    let (base_repeat, out_repeat) =
        emit_documents_with_cache_mode(&base, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("base repeat emit");
    assert!(
        out_repeat.expect("cache outcome").is_hit(),
        "option-specific TierProfile slots must keep base entry warm"
    );
    assert_eq!(base_repeat, base_doc);
}

#[test]
fn switching_profiles_stores_disjoint_entries_for_all_supported_profiles() {
    let work = tempfile::tempdir().expect("tempdir");
    write_package(
        work.path(),
        "profiles_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    let mut docs = Vec::new();
    for profile in SUPPORTED_KIR_PROFILES {
        let (doc, out) = emit_documents_with_cache_mode(
            &config,
            &entry,
            profile,
            Some(CacheControlMode::Enabled),
        )
        .unwrap_or_else(|diags| panic!("{profile}: {diags:?}"));
        let out = out.expect("cache outcome");
        assert!(!out.is_hit(), "{profile}: initial emit must miss");
        decode_and_assert_profile(&doc, profile);
        docs.push((*profile, doc));
    }

    // All 6 profiles must coexist cleanly and hit on the second pass.
    for (profile, expected_doc) in docs {
        let (doc, out) = emit_documents_with_cache_mode(
            &config,
            &entry,
            profile,
            Some(CacheControlMode::Enabled),
        )
        .unwrap_or_else(|diags| panic!("{profile} repeat: {diags:?}"));
        let out = out.expect("cache outcome");
        assert!(out.is_hit(), "{profile}: repeat emit must hit");
        assert_eq!(doc, expected_doc);
    }
}

#[test]
fn corrupt_blob_fails_closed_relowers_and_heals_store() {
    let work = tempfile::tempdir().expect("tempdir");
    write_package(
        work.path(),
        "corrupt_blob_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    let (expected_doc, out1) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("initial emit");
    let PackageKirComputeOutcome::Recomputed { payload_digest, .. } = out1.expect("cache outcome")
    else {
        panic!("expected initial miss");
    };

    // Corrupt the cached KIR payload blob on disk.
    let store = GenerationStore::for_v2_route(store_root(work.path()), V2HeadRoute::kir());
    let blob_path = store
        .blobs()
        .blob_path(&payload_digest.sha256)
        .expect("blob path");
    fs::write(&blob_path, b"corrupted-kir-bytes").expect("corrupt blob");

    let (healed_doc, out2) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("relower after corruption");
    let out2 = out2.expect("cache outcome");
    assert!(!out2.is_hit(), "corrupt blob must fail closed as a miss");
    assert!(matches!(
        out2.miss_reason(),
        Some(PackageKirMissReason::InvalidBlob { .. })
    ));
    assert_eq!(healed_doc, expected_doc);

    // Subsequent emit hits cleanly again.
    let (repeat_doc, out3) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("post-heal hit");
    assert!(out3.expect("cache outcome").is_hit());
    assert_eq!(repeat_doc, expected_doc);
}

#[test]
fn wrong_target_blob_fails_closed_at_validator_and_relowers() {
    let work = tempfile::tempdir().expect("tempdir");
    write_package(
        work.path(),
        "wrong_target_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    let (metal_doc, out_metal) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("metal emit");
    assert!(!out_metal.expect("metal outcome").is_hit());

    let (cranelift_doc, out_clif) = emit_documents_with_cache_mode(
        &config,
        &entry,
        "cranelift",
        Some(CacheControlMode::Enabled),
    )
    .expect("cranelift emit");
    assert!(!out_clif.expect("cranelift outcome").is_hit());

    // Poison the metal slot with the valid cranelift document AND matching metadata/blob digests
    // so only Gate 4 (decode_programs + target descriptor check) can catch it.
    let store = GenerationStore::for_v2_route(store_root(work.path()), V2HeadRoute::kir());
    let managed = ManagedCache::new(
        store.clone(),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    let pinned = match managed.open_pinned_generation().expect("open pinned") {
        radix::program::ir_cache::CacheOpOutcome::Completed(Some(pinned)) => pinned,
        other => panic!("expected pinned generation, got {other:?}"),
    };
    let mut manifest = pinned.manifest().clone();
    drop(pinned);

    let (clif_digest, _) = store
        .blobs()
        .publish_bytes(cranelift_doc.as_bytes(), PayloadEncoding::Text)
        .expect("publish cranelift bytes");
    let mut metal_meta_digest = None;
    for artifact in &mut manifest.artifacts {
        if artifact.tier == ArtifactTier::Kir
            && matches!(
                &artifact.profile.policy,
                radix::program::ir_cache::TierPolicy::Kir { kir_profile }
                    if kir_profile.starts_with("package-kir-v1:metal@")
            )
            && artifact.display_name.as_deref() != Some(PACKAGE_KIR_METADATA_DISPLAY_NAME)
        {
            artifact.payload_digest = clif_digest.clone();
            metal_meta_digest = artifact.metadata_digest.clone();
        }
    }
    let metal_meta_sha = metal_meta_digest.expect("metal metadata digest");
    let meta_path = store
        .blobs()
        .blob_path(&metal_meta_sha)
        .expect("meta blob path");
    let meta_bytes = fs::read(meta_path).expect("read metal meta");
    let mut record = PackageKirCacheRecord::from_canonical_json(
        std::str::from_utf8(&meta_bytes).expect("utf8 meta"),
    )
    .expect("decode metal record");
    record.payload_digest = PayloadDigest::compute(cranelift_doc.as_bytes(), PayloadEncoding::Text);
    record.record_digest = record.compute_record_digest();
    let new_meta_json = record.to_canonical_json().expect("encode poisoned meta");
    let (new_meta_digest, _) = store
        .blobs()
        .publish_bytes(new_meta_json.as_bytes(), PayloadEncoding::Text)
        .expect("publish poisoned meta");
    for artifact in &mut manifest.artifacts {
        if artifact.tier == ArtifactTier::Kir
            && matches!(
                &artifact.profile.policy,
                radix::program::ir_cache::TierPolicy::Kir { kir_profile }
                    if kir_profile.starts_with("package-kir-v1:metal@")
            )
        {
            if artifact.display_name.as_deref() == Some(PACKAGE_KIR_METADATA_DISPLAY_NAME) {
                artifact.payload_digest = new_meta_digest.clone();
            } else {
                artifact.metadata_digest = Some(new_meta_digest.sha256.clone());
            }
        }
    }
    let poisoned_manifest = radix::program::ir_cache::GenerationManifest::build(
        manifest.package.clone(),
        manifest.entry.clone(),
        manifest.derivation_inputs_digest.clone(),
        manifest.artifacts.clone(),
        manifest.links.clone(),
    )
    .expect("rebuild poisoned manifest");
    store
        .commit_generation(&poisoned_manifest)
        .expect("commit poisoned generation");

    let (repaired_doc, out_repair) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("repair emit");
    let out_repair = out_repair.expect("repair outcome");
    assert!(!out_repair.is_hit(), "wrong-target blob must fail closed");
    assert!(matches!(
        out_repair.miss_reason(),
        Some(PackageKirMissReason::InvalidPayload { .. })
    ));
    assert_eq!(repaired_doc, metal_doc);
    decode_and_assert_profile(&repaired_doc, "metal");
}

#[test]
fn entryless_package_falls_back_cleanly_without_caching() {
    let work = tempfile::tempdir().expect("tempdir");
    write_package(
        work.path(),
        "entryless_demo",
        &[("src/main.fab", MAIN_WITH_KERNEL_ONLY)],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    let (doc, out) = emit_documents_with_cache_mode(
        &config,
        &entry,
        "cranelift",
        Some(CacheControlMode::Enabled),
    )
    .expect("entryless emit");
    assert!(
        out.is_none(),
        "incomplete G3 demand evidence must fail closed to uncached path"
    );
    decode_and_assert_profile(&doc, "cranelift");
}

#[test]
fn warning_bearing_package_skips_caching_cleanly() {
    let work = tempfile::tempdir().expect("tempdir");
    let warning_main =
        MAIN_WITH_DEVICE_CALLER.replace("let f32 ? \u{2190} out[[0]]", "print out[[0]]");
    write_package(
        work.path(),
        "warning_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", &warning_main),
        ],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    let (doc, out) =
        emit_documents_with_cache_mode(&config, &entry, "metal", Some(CacheControlMode::Enabled))
            .expect("warning-bearing emit");
    assert!(out.is_none(), "warning-bearing package must skip caching");
    assert!(!store_root(work.path()).exists());
    decode_and_assert_profile(&doc, "metal");
}

#[test]
fn unknown_profile_is_refused_with_device_unsupported_code() {
    let diagnostics = emit_documents(&Config::default(), Path::new("unused.fab"), "unknown-kir")
        .expect_err("unknown profile must fail");
    let [diagnostic] = diagnostics.as_slice() else {
        panic!("expected single diagnostic, got {diagnostics:?}");
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::DeviceUnsupported)
    );
    assert_eq!(
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "code")
            .map(|arg| arg.value.as_str()),
        Some("E_DEVICE_UNSUPPORTED")
    );
}

#[test]
fn faber_kernel_symbol_suffix_propagates_to_kir_for_concrete_and_generic_kernels() {
    let work = tempfile::tempdir().expect("tempdir");
    let source = "\
+++ toml
locale = \"en\"

+++ faber
@ public
@ faber kernel { suffix = \"cutlass\" }
kernel scale(tensor<f32, [4]> a, mut tensor<f32, [4]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← x * 2.0
    }
}

@ public
@ faber kernel { suffix = \"cutlass_gen\" }
kernel add_one<float F>(tensor<F, [4]> a, mut tensor<F, [4]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← x + 1.0
    }
}

main {
    let tensor<f32, [4]> a ↤ [1.0, 2.0, 3.0, 4.0]
    mut tensor<f32, [4]> out ↤ [0.0, 0.0, 0.0, 0.0]
    scale(a, mut out)
    add_one<f32>(a, mut out)
}
";
    write_package(
        work.path(),
        "kernel_suffix_demo",
        &[("src/main.fab", source)],
    );
    let entry = work.path().join("src/main.fab");
    let config = base_config();

    for profile in ["nvptx-sm80", "metal", "amdgcn-gfx942", "wgsl"] {
        let doc = emit_documents(&config, &entry, profile)
            .unwrap_or_else(|diags| panic!("emit {profile} KIR failed: {diags:?}"));
        decode_and_assert_profile(&doc, profile);
        let body = doc
            .strip_prefix(PACKAGE_KIR_DOCUMENT_HEADER)
            .and_then(|rest| rest.strip_suffix('\n'))
            .expect("KIR header and trailing newline");
        let programs = radix_kir::program_codec::decode_programs(body).expect("decode KIR");
        let kernel_names: Vec<&str> = programs
            .iter()
            .flat_map(|(program, _)| program.stages.iter())
            .map(radix_kir::Stage::name)
            .collect();
        assert!(
            kernel_names.iter().any(|name| name.ends_with("_cutlass")),
            "expected concrete kernel ending in `_cutlass` on {profile}, got: {kernel_names:?}"
        );
        assert!(
            kernel_names
                .iter()
                .any(|name| name.ends_with("_cutlass_gen")),
            "expected generic kernel ending in `_cutlass_gen` on {profile}, got: {kernel_names:?}"
        );
    }
}
