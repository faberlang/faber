//! End-to-end tests for profile-keyed package-wide KIR caching (#361 / I5).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{Expr, KernelTier, Launch, Param, ScalarType, Size, Target as KirTarget};
use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{Config, DeviceMode};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

use super::*;
use crate::analyze::{AnalysisSeams, AnalyzedProgram, analyze_package};
use crate::discovery::PackageSpec;
use crate::ir_cache::policy_fingerprint::{
    CommandMode, DiagnosticCapPolicy, ModeAndLintPolicy, POLICY_FINGERPRINT_SCHEMA_VERSION,
    ProducerIdentity, ReaderPackFingerprint, SourcePolicyInputs, TargetPolicyInputs,
    TierLoweringPolicy,
};
use crate::ir_cache::{
    BlobMissReason, CacheControlMode, DemandFallbackReason, GenerationStore, StorageBudget,
    StoreFaultPolicy, capture_device_demand_snapshot,
};
use crate::library::LibraryResolver;
use crate::qualify::qualify_program_with_report;

fn test_seams() -> AnalysisSeams {
    fn locale_loader(
        _input: &Path,
        _locale: Option<&str>,
    ) -> Result<Option<LocalePack>, Box<Diagnostic>> {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en"))
            .expect("load English locale pack");
        Ok(Some(pack))
    }
    fn accept_manifest(_spec: &PackageSpec) -> Result<(), Box<Diagnostic>> {
        Ok(())
    }
    fn empty_resolver(
        _config: &Config,
        _package_root: &Path,
    ) -> Result<LibraryResolver, Vec<Diagnostic>> {
        Ok(LibraryResolver::with_optional_home(None))
    }
    AnalysisSeams {
        locale_loader,
        manifest_validator: accept_manifest,
        resolver_for_package: empty_resolver,
    }
}

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack")
}

fn neutral_config() -> Config {
    Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack(en_pack())
}

fn clif_config() -> Config {
    Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack(en_pack())
}

fn write_package(root: &Path, name: &str, files: &[(&str, &str)]) {
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n[locale]\nlocale = \"en\"\n"
    );
    fs::write(root.join("faber.toml"), manifest).expect("write faber.toml");
    for (rel, body) in files {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("mkdir parent");
        }
        fs::write(full, body).expect("write source");
    }
}

fn analyze_qualify_snapshot(
    root: &Path,
    qualify_cfg: &Config,
) -> (AnalyzedProgram, DeviceDemandSnapshot) {
    let mut program = analyze_package(&neutral_config(), &root.join("src/main.fab"), &test_seams())
        .expect("analyze package");
    assert!(
        program.diagnostics.iter().all(|d| !d.is_error()),
        "unexpected analysis diagnostics: {:?}",
        program.diagnostics
    );
    let (report, result) = qualify_program_with_report(&mut program, qualify_cfg);
    assert!(result.is_ok(), "qualification failed: {result:?}");
    let snapshot = capture_device_demand_snapshot(&program, qualify_cfg, &report)
        .expect("capture device demand snapshot");
    (program, snapshot)
}

fn source_digests_for(
    root: &Path,
    snapshot: &DeviceDemandSnapshot,
) -> BTreeMap<LogicalModuleId, Sha256Hex> {
    let mut out = BTreeMap::new();
    for module in snapshot.module_summaries.keys() {
        let bytes = fs::read(root.join(&module.source_path)).expect("read module source");
        out.insert(module.clone(), Sha256Hex::of_bytes(&bytes));
    }
    out
}

fn kir_doc_for_profile(profile: &str, program_name: &str) -> Vec<u8> {
    let target = KirTarget::builtin(&radix_kir::target::TargetId::new(profile))
        .expect("supported built-in KIR target");
    let mut kernel = KernelBuilder::new("k");
    kernel.param(Param::Scalar {
        name: "n".into(),
        ty: ScalarType::U32.into(),
    });
    kernel.assumptions(vec![Expr::compare(
        radix_kir::ir::CompareOp::Ge,
        Expr::ScalarOf("n".into()),
        Expr::u32(1),
    )]);
    let mut builder = ProgramBuilder::new(program_name, &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    let encoded = radix_kir::program_codec::encode_programs(&[(program, target)])
        .expect("encode schema-1 KIR collection");
    format!("{PACKAGE_KIR_DOCUMENT_HEADER}{encoded}\n").into_bytes()
}

fn validate_kir_section(section: &str, expected_profile: &str) -> Result<(), String> {
    let expected = KirTarget::builtin(&radix_kir::target::TargetId::new(expected_profile))
        .ok_or_else(|| format!("unknown KIR profile `{expected_profile}`"))?;
    let programs = radix_kir::program_codec::decode_programs(section)
        .map_err(|err| format!("KIR decode failed: {err}"))?;
    if programs.is_empty() {
        return Err("KIR collection is empty".to_owned());
    }
    for (_, target) in &programs {
        if target != &expected {
            return Err(format!(
                "KIR target mismatch: expected `{}`, found `{}`",
                expected.id, target.id
            ));
        }
    }
    Ok(())
}

fn policy_for(
    kir_profile: &str,
    kir_schema_version: u32,
    options: &PackageKirOptions,
    producer_version: &str,
    producer_build_identity: Option<&str>,
    edition: &str,
) -> EffectivePolicyFingerprint {
    EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: producer_version.to_owned(),
            build_identity: producer_build_identity.map(str::to_owned),
            features: BTreeSet::from(["device".to_owned(), "kir".to_owned()]),
        },
        reader: ReaderPackFingerprint {
            locale_name: "en".to_owned(),
            rows_digest: Sha256Hex::of_bytes(b"en-pack-rows"),
            explicit_selection: false,
            identity_library_member_surfaces: false,
        },
        source: SourcePolicyInputs {
            edition: edition.to_owned(),
            edition_explicit: false,
            frontmatter: BTreeMap::new(),
        },
        mode: ModeAndLintPolicy {
            command_mode: CommandMode::Emit,
            is_test_section: false,
            self_test_import: None,
            deny_warnings: false,
            deny_deprecated: false,
            rules: Vec::new(),
            cap: DiagnosticCapPolicy::None,
            complexity_budget: None,
            kernel_complexity_budget: None,
            header_comment_budget: None,
            lint_annotation_bindings: BTreeMap::new(),
        },
        embedded_inputs: BTreeMap::new(),
        tier_lowering: TierLoweringPolicy {
            profile: TierProfile {
                schema_version: kir_schema_version,
                provider_carriage: ProviderCarriageMode::NotApplicable,
                policy: TierPolicy::Kir {
                    kir_profile: kir_profile.to_owned(),
                },
            },
            wire_shape_digest: Sha256Hex::of_bytes(b"kir-wire-shape-v1"),
            deny_kernel_tiers: options.deny_kernel_tiers,
            deterministic_kernels: options.deterministic_kernels,
            providers_none: false,
            no_fuse: options.no_fuse,
            preserve_imported_param_access_markers: false,
            allow_bodyless_functions: false,
            cross_module_numeric_specialize: "defer_to_package".to_owned(),
            device_mode: options.device_mode.clone(),
            kernel_lowering: "device".to_owned(),
            stream_chunk_bytes: None,
            extra_lowering_switches: BTreeMap::new(),
        },
        target: TargetPolicyInputs {
            target_identity: format!("kir:{kir_profile}"),
            target_explicit: true,
            target_bindings_explicit: false,
            plugin_compatibility: None,
            target_knobs: BTreeMap::new(),
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    }
}

fn build_inputs_from_package(
    root: &Path,
    qualify_cfg: &Config,
    kir_profile: &str,
) -> (
    PackageKirCacheKeyInputs,
    EffectivePolicyFingerprint,
    DeviceDemandSnapshot,
) {
    let (_program, snapshot) = analyze_qualify_snapshot(root, qualify_cfg);
    let source_digests = source_digests_for(root, &snapshot);
    let associated_modules: BTreeSet<LogicalModuleId> =
        snapshot.module_summaries.keys().cloned().collect();
    let options = PackageKirOptions::from_config(qualify_cfg);
    let package = snapshot.package.clone();
    let kernel_graph = PackageKirKernelGraph::from_demand_snapshot(
        snapshot.clone(),
        source_digests,
        BTreeMap::new(),
    );
    let inputs = PackageKirCacheKeyInputs {
        cache_schema_version: PACKAGE_KIR_CACHE_SCHEMA_VERSION,
        kir_schema_version: radix_kir::program_codec::SCHEMA_VERSION,
        package,
        kir_profile: kir_profile.to_owned(),
        producer_version: "1.40.0".to_owned(),
        producer_build_identity: Some("commit-0123456789abcdef".to_owned()),
        edition: "balbus".to_owned(),
        options: options.clone(),
        kernel_graph,
        associations: PackageKirAssociations::default_device(associated_modules),
        validation_mode: PackageKirValidationMode::HardwareFreeValidation,
    };
    let policy = policy_for(
        kir_profile,
        1,
        &options,
        "1.40.0",
        Some("commit-0123456789abcdef"),
        "balbus",
    );
    (inputs, policy, snapshot)
}

fn open_cache(cache_root: &Path, mode: CacheControlMode) -> PackageKirCache {
    let store = GenerationStore::new(cache_root);
    let managed = ManagedCache::new(
        store,
        mode,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    PackageKirCache::new(managed)
}

const HELPER_SOURCE_V1: &str = "@ public\nfn shared_scale(f32 hi) → f32 ∴ (hi * hi) / hi\n";

const HELPER_SOURCE_V2: &str = "@ public\nfn shared_scale(f32 hi) → f32 ∴ (hi * 2.0) / hi\n";

const MAIN_HOST_ONLY: &str = "\
+++ toml
locale = \"en\"
+++ faber

import from \"./helpers\" let helpers

@ public
kernel fill<size N>(mut tensor<f32, [N]> out) → void {
    for from out at [i] thread lane let old {
        out[[i]] ← 1.0
    }
}

main {
    let f32 hi ← 1.0e20
    let f32 ? ← helpers.shared_scale(hi)
}
";

const MAIN_WITH_DEVICE_CALLER: &str = "\
+++ toml
locale = \"en\"
+++ faber

import from \"./helpers\" let helpers

@ public
kernel fill<size N>(mut tensor<f32, [N]> out) → void {
    for from out at [i] thread lane let old {
        out[[i]] ← 1.0
    }
}

main {
    let f32 hi ← 1.0e20
    let f32 ? ← helpers.shared_scale(hi)
    do eligible {
        let f32 ? ← helpers.shared_scale(hi)
    }
}
";

#[test]
fn supported_kir_profiles_match_radix_kir_builtins() {
    let builtin_ids: BTreeSet<String> = KirTarget::builtins()
        .into_iter()
        .map(|target| target.id.0)
        .collect();
    let cached_ids: BTreeSet<String> = SUPPORTED_KIR_PROFILES
        .iter()
        .map(|id| (*id).to_owned())
        .collect();
    assert_eq!(
        cached_ids, builtin_ids,
        "SUPPORTED_KIR_PROFILES must stay in lockstep with radix_kir::Target::builtins()"
    );
}

#[test]
fn package_kir_repeat_hit_skips_compute_and_preserves_bytes_and_associations() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    let cache_dir = tempfile::tempdir().expect("cache tempdir");
    write_package(
        pkg.path(),
        "kir_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );

    let (inputs, policy, _snapshot) =
        build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
    let expected_bytes = kir_doc_for_profile("metal", "fill_v1");
    let compute_calls = AtomicUsize::new(0);

    let first = cache
        .lookup_or_compute(&inputs, &policy, validate_kir_section, || {
            compute_calls.fetch_add(1, Ordering::SeqCst);
            Ok(expected_bytes.clone())
        })
        .expect("first compute");
    assert!(!first.is_hit());
    assert_eq!(
        first.miss_reason(),
        Some(&PackageKirMissReason::NoGeneration)
    );
    assert_eq!(compute_calls.load(Ordering::SeqCst), 1);
    assert_eq!(first.bytes(), expected_bytes.as_slice());
    assert_eq!(first.associations(), &inputs.associations);
    assert_eq!(
        first.admission().validation_mode,
        PackageKirValidationMode::HardwareFreeValidation
    );
    assert!(!first.admission().validation_mode.executes_on_device());

    let second = cache
        .lookup_or_compute(&inputs, &policy, validate_kir_section, || {
            compute_calls.fetch_add(1, Ordering::SeqCst);
            Ok(b"must-not-run".to_vec())
        })
        .expect("repeat lookup");
    assert!(second.is_hit());
    assert_eq!(compute_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second.bytes(), expected_bytes.as_slice());
    assert_eq!(second.associations(), &inputs.associations);
    assert_eq!(
        second.associations().device_document,
        PACKAGE_KIR_DEFAULT_DEVICE_DOCUMENT
    );
    assert!(second.associations().associated_modules.len() == 2);
    assert_eq!(
        second.admission().validation_mode,
        PackageKirValidationMode::HardwareFreeValidation
    );
    assert!(!second.admission().validation_mode.executes_on_device());
}

#[test]
fn package_kir_misses_on_caller_demand_change_via_g3() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    let cache_dir = tempfile::tempdir().expect("cache tempdir");
    let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
    let compute_calls = AtomicUsize::new(0);

    // Phase 1: helper is called only from host context.
    write_package(
        pkg.path(),
        "demand_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_HOST_ONLY),
        ],
    );
    let (inputs_host, policy_host, snap_host) =
        build_inputs_from_package(pkg.path(), &clif_config(), "cranelift");
    let key_host = PackageKirCacheKey::derive(&inputs_host, &policy_host).expect("host key");
    let host_doc = kir_doc_for_profile("cranelift", "fill_host_only");
    let out1 = cache
        .lookup_or_compute(&inputs_host, &policy_host, validate_kir_section, || {
            compute_calls.fetch_add(1, Ordering::SeqCst);
            Ok(host_doc.clone())
        })
        .expect("phase 1 compute");
    assert!(!out1.is_hit());
    assert_eq!(compute_calls.load(Ordering::SeqCst), 1);

    // Phase 2: unchanged helper, ONLY caller demand changes (device caller added).
    let helper_before = fs::read(pkg.path().join("src/helpers.fab")).expect("helper before");
    write_package(
        pkg.path(),
        "demand_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let helper_after = fs::read(pkg.path().join("src/helpers.fab")).expect("helper after");
    assert_eq!(helper_before, helper_after, "helper must stay unchanged");

    let (inputs_dev, policy_dev, snap_dev) =
        build_inputs_from_package(pkg.path(), &clif_config(), "cranelift");
    let key_dev = PackageKirCacheKey::derive(&inputs_dev, &policy_dev).expect("device key");
    assert_ne!(
        snap_host.snapshot_digest, snap_dev.snapshot_digest,
        "G3 demand snapshot must reflect added device caller"
    );
    assert_ne!(
        key_host.digest(),
        key_dev.digest(),
        "caller-driven device demand change must produce a distinct KIR key"
    );
    let dev_doc = kir_doc_for_profile("cranelift", "fill_with_device_helper");
    let out2 = cache
        .lookup_or_compute(&inputs_dev, &policy_dev, validate_kir_section, || {
            compute_calls.fetch_add(1, Ordering::SeqCst);
            Ok(dev_doc.clone())
        })
        .expect("phase 2 recompute");
    assert!(!out2.is_hit());
    assert_eq!(compute_calls.load(Ordering::SeqCst), 2);
    assert_eq!(out2.bytes(), dev_doc.as_slice());

    // Phase 3: remove the device caller again — G3 demand returns to host-only.
    write_package(
        pkg.path(),
        "demand_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_HOST_ONLY),
        ],
    );
    let (inputs_removed, policy_removed, snap_removed) =
        build_inputs_from_package(pkg.path(), &clif_config(), "cranelift");
    let key_removed =
        PackageKirCacheKey::derive(&inputs_removed, &policy_removed).expect("removed key");
    assert_ne!(snap_dev.snapshot_digest, snap_removed.snapshot_digest);
    assert_eq!(key_removed.digest(), key_host.digest());
}

#[test]
fn package_kir_misses_on_helper_body_change() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    let cache_dir = tempfile::tempdir().expect("cache tempdir");
    let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
    let compute_calls = AtomicUsize::new(0);

    write_package(
        pkg.path(),
        "helper_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let (inputs_v1, policy_v1, _) = build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let doc_v1 = kir_doc_for_profile("metal", "helper_v1");
    cache
        .lookup_or_compute(&inputs_v1, &policy_v1, validate_kir_section, || {
            compute_calls.fetch_add(1, Ordering::SeqCst);
            Ok(doc_v1.clone())
        })
        .expect("v1");
    assert_eq!(compute_calls.load(Ordering::SeqCst), 1);

    write_package(
        pkg.path(),
        "helper_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V2),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let (inputs_v2, policy_v2, _) = build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let key_v1 = PackageKirCacheKey::derive(&inputs_v1, &policy_v1).expect("k1");
    let key_v2 = PackageKirCacheKey::derive(&inputs_v2, &policy_v2).expect("k2");
    assert_ne!(
        key_v1.qualified_graph_digest(),
        key_v2.qualified_graph_digest()
    );
    assert_ne!(key_v1.digest(), key_v2.digest());

    let doc_v2 = kir_doc_for_profile("metal", "helper_v2");
    let out2 = cache
        .lookup_or_compute(&inputs_v2, &policy_v2, validate_kir_section, || {
            compute_calls.fetch_add(1, Ordering::SeqCst);
            Ok(doc_v2.clone())
        })
        .expect("v2");
    assert!(!out2.is_hit());
    assert_eq!(compute_calls.load(Ordering::SeqCst), 2);
    assert_eq!(out2.bytes(), doc_v2.as_slice());
}

#[test]
fn package_kir_keys_by_profile_merges_and_refuses_unsupported_profiles() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    let cache_dir = tempfile::tempdir().expect("cache tempdir");
    write_package(
        pkg.path(),
        "profile_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
    let (metal_inputs, metal_policy, _) =
        build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let (clif_inputs, clif_policy, _) =
        build_inputs_from_package(pkg.path(), &clif_config(), "cranelift");

    let metal_doc = kir_doc_for_profile("metal", "k_metal");
    let clif_doc = kir_doc_for_profile("cranelift", "k_clif");
    let calls = AtomicUsize::new(0);

    let r1 = cache
        .lookup_or_compute(&metal_inputs, &metal_policy, validate_kir_section, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(metal_doc.clone())
        })
        .expect("metal");
    assert!(!r1.is_hit());

    // Different profile misses and merges into the same generation without evicting `metal`.
    let r2 = cache
        .lookup_or_compute(&clif_inputs, &clif_policy, validate_kir_section, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(clif_doc.clone())
        })
        .expect("cranelift");
    assert!(!r2.is_hit());
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // Switching back to `metal` hits!
    let r3 = cache
        .lookup_or_compute(&metal_inputs, &metal_policy, validate_kir_section, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(b"must-not-run".to_vec())
        })
        .expect("metal repeat");
    assert!(r3.is_hit());
    assert_eq!(r3.bytes(), metal_doc.as_slice());
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // Unsupported or empty profiles are refused fail-closed.
    for bad_profile in ["", "  ", "vulkan", "logical", "clif-host", "unknown-gpu"] {
        let mut bad_inputs = metal_inputs.clone();
        bad_inputs.kir_profile = bad_profile.to_owned();
        let mut bad_policy = metal_policy.clone();
        bad_policy.tier_lowering.profile.policy = TierPolicy::Kir {
            kir_profile: bad_profile.to_owned(),
        };
        let err = PackageKirCacheKey::derive(&bad_inputs, &bad_policy)
            .expect_err("unsupported profile must fail closed");
        assert!(
            matches!(err, PackageKirKeyError::UnsupportedKirProfile { .. }),
            "profile `{bad_profile}` produced unexpected error: {err:?}"
        );
    }
}

#[test]
fn package_kir_misses_on_numerical_safety_and_policy_settings() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    let cache_dir = tempfile::tempdir().expect("cache tempdir");
    write_package(
        pkg.path(),
        "policy_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);

    let (base_inputs, base_policy, _) =
        build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let base_key = PackageKirCacheKey::derive(&base_inputs, &base_policy).expect("base key");
    let base_doc = kir_doc_for_profile("metal", "base");
    cache
        .lookup_or_compute(&base_inputs, &base_policy, validate_kir_section, || {
            Ok(base_doc.clone())
        })
        .expect("seed base");

    // 1. deterministic_kernels
    let mut det_cfg = clif_config();
    det_cfg.deterministic_kernels = true;
    let (det_inputs, det_policy, _) = build_inputs_from_package(pkg.path(), &det_cfg, "metal");
    let det_key = PackageKirCacheKey::derive(&det_inputs, &det_policy).expect("det key");
    assert_ne!(base_key.digest(), det_key.digest());
    assert!(matches!(
        cache
            .lookup(&det_inputs, &det_policy, validate_kir_section)
            .expect("det lookup"),
        PackageKirLookupOutcome::Miss(PackageKirMissReason::EntryNotFound)
    ));

    // 2. deny_kernel_tiers (--safe)
    let mut safe_cfg = clif_config();
    safe_cfg.deny_kernel_tiers = true;
    let (safe_inputs, safe_policy, _) = build_inputs_from_package(pkg.path(), &safe_cfg, "metal");
    let safe_key = PackageKirCacheKey::derive(&safe_inputs, &safe_policy).expect("safe key");
    assert_ne!(base_key.digest(), safe_key.digest());
    assert!(matches!(
        cache
            .lookup(&safe_inputs, &safe_policy, validate_kir_section)
            .expect("safe lookup"),
        PackageKirLookupOutcome::Miss(PackageKirMissReason::EntryNotFound)
    ));

    // 3. DeviceMode (Explicit vs Eligible)
    let mut elig_cfg = clif_config();
    elig_cfg.device_mode = DeviceMode::Eligible;
    let (elig_inputs, elig_policy, _) = build_inputs_from_package(pkg.path(), &elig_cfg, "metal");
    let elig_key = PackageKirCacheKey::derive(&elig_inputs, &elig_policy).expect("elig key");
    assert_ne!(base_key.digest(), elig_key.digest());
    assert!(matches!(
        cache
            .lookup(&elig_inputs, &elig_policy, validate_kir_section)
            .expect("elig lookup"),
        PackageKirLookupOutcome::Miss(PackageKirMissReason::EntryNotFound)
    ));

    // 4. no_fuse
    let mut no_fuse_cfg = clif_config();
    no_fuse_cfg.no_fuse = true;
    let (nf_inputs, nf_policy, _) = build_inputs_from_package(pkg.path(), &no_fuse_cfg, "metal");
    let nf_key = PackageKirCacheKey::derive(&nf_inputs, &nf_policy).expect("no_fuse key");
    assert_ne!(base_key.digest(), nf_key.digest());

    // 5. kir_schema_version
    let mut schema_inputs = base_inputs.clone();
    schema_inputs.kir_schema_version = 2;
    let mut schema_policy = base_policy.clone();
    schema_policy.tier_lowering.profile.schema_version = 2;
    let schema_key =
        PackageKirCacheKey::derive(&schema_inputs, &schema_policy).expect("schema key");
    assert_ne!(base_key.digest(), schema_key.digest());

    // 6. producer_build_identity
    let mut build_inputs = base_inputs.clone();
    build_inputs.producer_build_identity = Some("commit-fedcba9876543210".to_owned());
    let mut build_policy = base_policy.clone();
    build_policy.producer.build_identity = Some("commit-fedcba9876543210".to_owned());
    let build_key = PackageKirCacheKey::derive(&build_inputs, &build_policy).expect("build key");
    assert_ne!(base_key.digest(), build_key.digest());

    // 7. Unknown producer build identity fails closed.
    let mut unknown_inputs = base_inputs.clone();
    unknown_inputs.producer_build_identity = Some("unknown".to_owned());
    assert!(matches!(
        PackageKirCacheKey::derive(&unknown_inputs, &base_policy),
        Err(PackageKirKeyError::UnknownProducerBuildIdentity)
    ));

    // 8. Policy disagreement fails closed.
    let mut mismatched_policy = base_policy.clone();
    mismatched_policy.tier_lowering.deterministic_kernels = true;
    assert!(matches!(
        PackageKirCacheKey::derive(&base_inputs, &mismatched_policy),
        Err(PackageKirKeyError::PolicyMismatch { .. })
    ));
}

#[test]
fn package_kir_rejects_corrupt_truncated_and_schema_mismatched_bytes() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    write_package(
        pkg.path(),
        "corrupt_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let (inputs, policy, _) = build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let valid_doc = kir_doc_for_profile("metal", "recovered");

    // Case 1: Truncated on-disk blob bytes (fails blob verification -> clean recompute).
    {
        let cache_dir = tempfile::tempdir().expect("cache1");
        let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
        let published = cache
            .publish(&inputs, &policy, &valid_doc, validate_kir_section)
            .expect("publish");
        let digest = match published {
            PackageKirPublishOutcome::Published { payload_digest, .. } => payload_digest,
            other => panic!("expected Published, got {other:?}"),
        };
        let blob_path = cache
            .managed_cache()
            .store()
            .blobs()
            .blob_path(&digest.sha256)
            .expect("blob path");
        fs::write(&blob_path, b"+++ toml\n\n+++ sexp kir\n(kir-programs").expect("truncate blob");

        let calls = AtomicUsize::new(0);
        let recovered = cache
            .lookup_or_compute(&inputs, &policy, validate_kir_section, || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(valid_doc.clone())
            })
            .expect("recompute after truncation");
        assert!(!recovered.is_hit());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(matches!(
            recovered.miss_reason(),
            Some(PackageKirMissReason::InvalidBlob {
                reason: BlobMissReason::LengthMismatch { .. }
                    | BlobMissReason::DigestMismatch { .. }
            })
        ));
        assert_eq!(recovered.bytes(), valid_doc.as_slice());
    }

    // Case 2: Schema-mismatched valid-SHA blob (fails decode_programs -> clean recompute).
    {
        let cache_dir = tempfile::tempdir().expect("cache2");
        let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
        let bad_schema_doc = format!(
            "{PACKAGE_KIR_DOCUMENT_HEADER}(kir-programs\n(kir (object (\"program\" (object)) (\"schema\" (number 99)) (\"target\" (string \"\"))))\n)\n"
        )
        .into_bytes();
        // Bypass validation using a permissive validator to simulate a stale schema blob on disk.
        cache
            .publish(&inputs, &policy, &bad_schema_doc, |_, _| Ok(()))
            .expect("seed bad schema");

        let calls = AtomicUsize::new(0);
        let recovered = cache
            .lookup_or_compute(&inputs, &policy, validate_kir_section, || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(valid_doc.clone())
            })
            .expect("recompute after schema mismatch");
        assert!(!recovered.is_hit());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(matches!(
            recovered.miss_reason(),
            Some(PackageKirMissReason::InvalidPayload { .. })
        ));
        assert_eq!(recovered.bytes(), valid_doc.as_slice());

        // Subsequent call now hits the freshly repaired entry!
        let repeat = cache
            .lookup_or_compute(&inputs, &policy, validate_kir_section, || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(b"must-not-run".to_vec())
            })
            .expect("hit after repair");
        assert!(repeat.is_hit());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    // Case 3: Wrong-target valid KIR collection stored under `metal`.
    {
        let cache_dir = tempfile::tempdir().expect("cache3");
        let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
        let wrong_target_doc = kir_doc_for_profile("cranelift", "wrong_target");
        cache
            .publish(&inputs, &policy, &wrong_target_doc, |_, _| Ok(()))
            .expect("seed wrong target");

        let lookup = cache
            .lookup(&inputs, &policy, validate_kir_section)
            .expect("lookup wrong target");
        assert!(
            matches!(lookup, PackageKirLookupOutcome::Miss(PackageKirMissReason::InvalidPayload { ref detail }) if detail.contains("target mismatch")),
            "expected target mismatch miss, got {lookup:?}"
        );
    }

    // Case 4: Corrupt companion metadata blob JSON.
    {
        let cache_dir = tempfile::tempdir().expect("cache4");
        let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
        let published = cache
            .publish(&inputs, &policy, &valid_doc, validate_kir_section)
            .expect("publish");
        let (key, gen_id) = match published {
            PackageKirPublishOutcome::Published {
                key, generation_id, ..
            } => (key, generation_id),
            other => panic!("expected Published, got {other:?}"),
        };
        let manifest_path = cache
            .managed_cache()
            .store()
            .generation_path(&gen_id)
            .expect("gen path");
        let raw_manifest = fs::read_to_string(&manifest_path).expect("read manifest");
        let manifest = GenerationManifest::from_canonical_json(&raw_manifest).expect("parse");
        let meta_rec = manifest
            .artifacts
            .iter()
            .find(|rec| rec.display_name.as_deref() == Some(PACKAGE_KIR_METADATA_DISPLAY_NAME))
            .expect("meta record");
        let meta_blob_path = cache
            .managed_cache()
            .store()
            .blobs()
            .blob_path(&meta_rec.payload_digest.sha256)
            .expect("meta blob path");
        fs::write(&meta_blob_path, b"{not valid json").expect("corrupt meta blob");

        let lookup = cache
            .lookup(&inputs, &policy, validate_kir_section)
            .expect("lookup corrupt meta");
        assert!(
            matches!(
                lookup,
                PackageKirLookupOutcome::Miss(
                    PackageKirMissReason::InvalidMetadata { .. }
                        | PackageKirMissReason::InvalidBlob {
                            reason: BlobMissReason::LengthMismatch { .. }
                                | BlobMissReason::DigestMismatch { .. }
                        }
                )
            ),
            "expected InvalidMetadata or InvalidBlob miss for key {:?}, got {lookup:?}",
            key.digest()
        );
    }
}

#[test]
fn package_kir_distinguishes_hardware_free_validation_from_gpu_execution() {
    assert!(!PackageKirValidationMode::HardwareFreeValidation.executes_on_device());
    assert!(PackageKirValidationMode::DeviceExecution.executes_on_device());
    assert!(
        !PackageKirAdmissionFacts::hardware_free_complete()
            .validation_mode
            .executes_on_device()
    );

    let pkg = tempfile::tempdir().expect("pkg tempdir");
    write_package(
        pkg.path(),
        "hwfree_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let (mut inputs, policy, _) = build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    inputs.validation_mode = PackageKirValidationMode::DeviceExecution;
    let err = PackageKirCacheKey::derive(&inputs, &policy)
        .expect_err("device execution mode must not be cached as KIR");
    assert_eq!(err, PackageKirKeyError::DeviceExecutionNotCached);

    // Tampered metadata claiming DeviceExecution must fail validation.
    let (ok_inputs, ok_policy, _) = build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let key = PackageKirCacheKey::derive(&ok_inputs, &ok_policy).expect("ok key");
    let mut rec = PackageKirCacheRecord {
        schema_version: PACKAGE_KIR_CACHE_SCHEMA_VERSION,
        kir_schema_version: 1,
        cache_key: key.digest().clone(),
        derivation_key: key.derivation_key().clone(),
        kir_profile: "metal".to_owned(),
        policy_fingerprint_digest: key.policy_fingerprint_digest().clone(),
        qualified_graph_digest: key.qualified_graph_digest().clone(),
        demand_snapshot_digest: key.demand_snapshot_digest().clone(),
        options: ok_inputs.options,
        associations: ok_inputs.associations,
        payload_digest: PayloadDigest::compute(b"x", PayloadEncoding::Text),
        admission: PackageKirAdmissionFacts {
            kir_schema_validated: true,
            device_associations_preserved: true,
            demand_snapshot_verified: true,
            validation_mode: PackageKirValidationMode::DeviceExecution,
        },
        record_digest: Sha256Hex::of_bytes(b""),
    };
    rec.record_digest = rec.compute_record_digest();
    assert!(rec.validate().is_err());
}

#[test]
fn package_kir_refuses_incomplete_demand_and_no_kernel_roots() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    write_package(
        pkg.path(),
        "refusal_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let (base_inputs, base_policy, _) =
        build_inputs_from_package(pkg.path(), &clif_config(), "metal");

    // Incomplete demand evidence fails closed.
    let mut incomplete = base_inputs.clone();
    incomplete.kernel_graph.demand_snapshot = incomplete
        .kernel_graph
        .demand_snapshot
        .with_incomplete_evidence(DemandFallbackReason::PackageHasNoEntryOrTest);
    assert!(matches!(
        PackageKirCacheKey::derive(&incomplete, &base_policy),
        Err(PackageKirKeyError::IncompleteDemandEvidence { .. })
    ));

    // Tampered demand snapshot digest fails closed.
    let mut tampered = base_inputs.clone();
    tampered.kernel_graph.demand_snapshot.snapshot_digest = Sha256Hex::of_bytes(b"tampered");
    assert!(matches!(
        PackageKirCacheKey::derive(&tampered, &base_policy),
        Err(PackageKirKeyError::InvalidDemandSnapshot { .. })
    ));

    // Missing kernel roots fails closed.
    let mut no_roots = base_inputs.clone();
    no_roots.kernel_graph.kernel_roots.clear();
    assert!(matches!(
        PackageKirCacheKey::derive(&no_roots, &base_policy),
        Err(PackageKirKeyError::NoKernelRoots)
    ));
}

#[test]
fn package_kir_gc_preserves_document_and_metadata_and_obeys_bypass() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    let cache_dir = tempfile::tempdir().expect("cache tempdir");
    write_package(
        pkg.path(),
        "gc_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let (inputs, policy, _) = build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let doc = kir_doc_for_profile("metal", "gc_live");

    // Bypass skips both reads and writes.
    let bypassed = open_cache(cache_dir.path(), CacheControlMode::Bypass);
    let out = bypassed
        .lookup_or_compute(&inputs, &policy, validate_kir_section, || Ok(doc.clone()))
        .expect("bypass compute");
    assert!(matches!(
        out.miss_reason(),
        Some(PackageKirMissReason::Bypassed)
    ));

    // Enabled publish + GC retains both document blob and companion metadata blob.
    let cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
    cache
        .publish(&inputs, &policy, &doc, validate_kir_section)
        .expect("publish");
    let report = cache.managed_cache().collect_garbage().expect("gc");
    assert_eq!(report.blobs_removed, 0);
    assert!(matches!(
        cache
            .lookup(&inputs, &policy, validate_kir_section)
            .expect("post-gc lookup"),
        PackageKirLookupOutcome::Hit(_)
    ));

    // Invalid device document names fail closed.
    for bad_name in ["../device.fab", "sub/device.fab", "device.txt", ".fab", ""] {
        let mut bad = inputs.clone();
        bad.associations.device_document = bad_name.to_owned();
        assert!(
            PackageKirCacheKey::derive(&bad, &policy).is_err(),
            "device document `{bad_name}` must be rejected"
        );
    }
}

#[test]
fn package_kir_framing_validator_rejects_malformed_envelopes() {
    assert!(extract_kir_document_section(b"\xff\xfe").is_err());
    assert!(extract_kir_document_section(b"+++ sexp kir\n(kir-programs)\n").is_err());
    assert!(extract_kir_document_section(b"+++ toml\n\n+++ sexp kir\n(kir-programs)").is_err());
    assert!(extract_kir_document_section(b"+++ toml\n\n+++ sexp kir\n   \n").is_err());
    assert!(
        extract_kir_document_section(
            b"+++ toml\n\n+++ sexp kir\n(kir-programs)\n+++ sexp hir\n()\n"
        )
        .is_err()
    );
    assert_eq!(
        extract_kir_document_section(b"+++ toml\n\n+++ sexp kir\n(kir-programs)\n"),
        Ok("(kir-programs)")
    );
}

#[test]
fn package_kir_coexists_with_host_mir_and_lir_in_shared_store() {
    let pkg = tempfile::tempdir().expect("pkg tempdir");
    let cache_dir = tempfile::tempdir().expect("cache tempdir");
    write_package(
        pkg.path(),
        "shared_store_demo",
        &[
            ("src/helpers.fab", HELPER_SOURCE_V1),
            ("src/main.fab", MAIN_WITH_DEVICE_CALLER),
        ],
    );
    let kir_cache = open_cache(cache_dir.path(), CacheControlMode::Enabled);
    let (kir_inputs, kir_policy, _) =
        build_inputs_from_package(pkg.path(), &clif_config(), "metal");
    let kir_doc = kir_doc_for_profile("metal", "shared_demo");

    kir_cache
        .publish(&kir_inputs, &kir_policy, &kir_doc, validate_kir_section)
        .expect("publish kir");

    let mir_cache = crate::ir_cache::HostMirCache::new(ManagedCache::new(
        GenerationStore::new(cache_dir.path()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::Strict,
    ));
    let mir_inputs = crate::ir_cache::HostMirCacheKeyInputs {
        cache_schema_version: crate::ir_cache::HOST_MIR_CACHE_SCHEMA_VERSION,
        module: LogicalModuleId::new(kir_inputs.package.clone(), "src/helpers.fab")
            .expect("mir module"),
        source_digest: Sha256Hex::of_bytes(HELPER_SOURCE_V1.as_bytes()),
        validated_hir_digest: Sha256Hex::of_bytes(b"hir"),
        imported_nominal_layouts_digest: Sha256Hex::of_bytes(b"layouts"),
        imported_function_params_digest: Sha256Hex::of_bytes(b"imported-params"),
        imported_interface_digests: BTreeMap::new(),
        resolved_imports: BTreeMap::new(),
        producer_version: kir_inputs.producer_version.clone(),
        producer_build_identity: kir_inputs.producer_build_identity.clone(),
        edition: kir_inputs.edition.clone(),
        policy: crate::ir_cache::HostMirLoweringPolicy::plain_host(false),
    };
    let mir_payload = b"(mir (schema 4) (program ()))";
    mir_cache
        .publish(&mir_inputs, mir_payload, PayloadEncoding::Text, |bytes| {
            if bytes.starts_with(b"(mir ") {
                Ok(())
            } else {
                Err("bad mir".to_owned())
            }
        })
        .expect("publish mir");

    let lir_cache = crate::ir_cache::HostLirCache::new(ManagedCache::new(
        GenerationStore::new(cache_dir.path()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::Strict,
    ));
    let lir_inputs = crate::ir_cache::HostLirCacheKeyInputs {
        cache_schema_version: crate::ir_cache::HOST_LIR_CACHE_SCHEMA_VERSION,
        wire_family: crate::ir_cache::HostLirWireFamily::Legacy,
        lir_schema_version: 1,
        module: LogicalModuleId::new(kir_inputs.package.clone(), "src/helpers.fab")
            .expect("lir module"),
        input_ir_digest: Sha256Hex::of_bytes(b"validated-mir-v1"),
        imported_interface_digests: BTreeMap::new(),
        producer_version: kir_inputs.producer_version.clone(),
        producer_build_identity: kir_inputs.producer_build_identity.clone(),
        edition: kir_inputs.edition.clone(),
        target_id: crate::ir_cache::HOST_LIR_PROFILE_CLIF_HOST.to_owned(),
        abi: crate::ir_cache::HostLirAbiProfile::clif_host(),
        lowering: crate::ir_cache::HostLirLoweringSettings::default(),
        package_transport: false,
    };
    let lir_payload = b"(lir (schema 1) (target clif-host))";
    lir_cache
        .publish(&lir_inputs, lir_payload, PayloadEncoding::Text, |bytes| {
            if bytes.starts_with(b"(lir ") {
                Ok(())
            } else {
                Err("bad lir".to_owned())
            }
        })
        .expect("publish lir");

    assert!(matches!(
        kir_cache
            .lookup(&kir_inputs, &kir_policy, validate_kir_section)
            .expect("lookup kir"),
        PackageKirLookupOutcome::Hit(_)
    ));
    assert!(matches!(
        mir_cache
            .lookup(&mir_inputs, |bytes| {
                if bytes.starts_with(b"(mir ") {
                    Ok(())
                } else {
                    Err("bad mir".to_owned())
                }
            })
            .expect("lookup mir"),
        crate::ir_cache::HostMirLookupOutcome::Hit(_)
    ));
    assert!(matches!(
        lir_cache
            .lookup(&lir_inputs, |bytes| {
                if bytes.starts_with(b"(lir ") {
                    Ok(())
                } else {
                    Err("bad lir".to_owned())
                }
            })
            .expect("lookup lir"),
        crate::ir_cache::HostLirLookupOutcome::Hit(_)
    ));
}

#[test]
fn package_kir_read_artifact_io_error_honors_fault_policy() {
    let io_err =
        crate::ir_cache::GenerationStoreError::BlobStore(crate::ir_cache::BlobStoreError::Io {
            path: std::path::PathBuf::from("blobs/aa/fake.blob"),
            operation: "read",
            detail: "input/output error".to_owned(),
        });
    assert!(matches!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::FailOpen,
            "read package KIR artifact",
            io_err.clone()
        ),
        Ok(CacheDegradationReason::IoFailure { .. })
    ));
    assert!(matches!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::Strict,
            "read package KIR artifact",
            io_err
        ),
        Err(crate::ir_cache::MaintenanceError::BlobStore(
            crate::ir_cache::BlobStoreError::Io { .. }
        ))
    ));

    let unsafe_err = crate::ir_cache::GenerationStoreError::UnsafePath {
        path: std::path::PathBuf::from("blobs/aa/link.blob"),
        detail: "symlink refused".to_owned(),
    };
    assert!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::FailOpen,
            "read package KIR artifact",
            unsafe_err
        )
        .is_err(),
        "unsafe path errors must never fail open"
    );
}
