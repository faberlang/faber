//! Fixture-driven invalidation and target-only reuse matrix at the HIR boundary (`#2997`).
//!
//! Exercises the shared HIR, invalidation planner, policy/input fingerprint, transport reuse,
//! diagnostic replay, and `#2996` carried-package replay controls across nine matrix categories
//! plus stale/corrupt cache entries:
//! 1. Implementation-only edits (local helper body change under `OmitCarried` and `IncludeCarried`)
//! 2. Public signature changes (exported contract change + breaking-caller diagnostic parity)
//! 3. Compile-time reads (`comptime` fold reuse, semantic-preserving vs value-changing republish,
//!    and fail-closed unknown/incomplete read handling)
//! 4. Changed external provider bodies (lock-pinned `ext:lib` body edit, signature unchanged)
//! 5. Reader changes (modified rows under same locale name and `en`↔`la` pack switch)
//! 6. Diagnostic policy changes (default, `--deny-warnings`, `--allow`, replay eligibility, and
//!    exact-hit refusal of warning-bearing builds)
//! 7. ABI/profile changes (`ProviderCarriageMode`, `host_float_widen`, `HirInitMode`,
//!    `supports_rational`, `HostLirCacheKey`, `HostMirCacheKey`, and exact-hit tier/carriage gates)
//! 8. Adding a target (reusing the `#2996` canonical HIR snapshot across `HirFaber`, `HirC`,
//!    `HirGo`, `HirRust`, and `MirClif` with zero extra frontend analyses, while keeping
//!    whole-package `"wasm"` target checks intact)
//! 9. Golden-only change as a separate oracle concern (does NOT invalidate compiler IR cache)
//!
//! Also verifies stale and corrupt entries across `TransportReuseKey`, `BlobStore`,
//! `DiagnosticReplayRecord`, `PackageInputFingerprint`, and `QualifiedPackageSnapshot`,
//! confirming fail-closed refusal and clean rebuild parity with fresh builds.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use radix_format::emit_from_analyzed;
use radix_module::codegen::Target;
use radix_module::diagnostics::{
    Diagnostic, Severity, render_expanded_with_pack, render_plain_with_pack,
};
use radix_module::driver::{
    Config, DiagnosticLevel, DiagnosticPolicy, DiagnosticRule, DiagnosticSelector,
};
use radix_module::file_interface::InterfaceLibraryIdentity;
use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind, HirLiteral};
use radix_module::locale::{LocalePack, latin_locale_pack, workspace_locale_pack_path};
use radix_types::DeviceMode;

use crate::analyze::analyze_carried_package::{
    QualifiedProviderInput, SnapshotEncoding, capture_qualified_package_snapshot,
    read_qualified_package_snapshot, reconstruct_qualified_package,
    write_qualified_package_snapshot,
};
use crate::analyze::{
    AnalyzedProgram, AnalyzedProgramNode, FrontendSkipAttempt, IncrementalPackageNode,
    analyze_package_capturing_comptime_reads, analyze_package_capturing_frontend_skip,
    analyze_package_forced_source, analyze_package_retaining_library_cache,
    analyze_package_with_frontend_skip, apply_remaining_diagnostic_policy, phase_counts,
    preflight_external_emitter,
};
use crate::discovery::discover_package;
use crate::ir_cache::{
    ArtifactTier, BlobMissReason, BlobPublishOutcome, BlobReadOutcome, BlobStore,
    CombinedInvalidationReason, CombinedMissReason, CommandMode, ComptimeReadManifest,
    ComptimeReevaluateReason, ComptimeReuseVerdict, ComptimeUnknownReadReason, DerivationKey,
    DiagnosticCapPolicy, DiagnosticPolicyScopeMode, DiagnosticReplayMissReason,
    DiagnosticReplayOutcome, DiagnosticReplayPolicy, DiagnosticReplayRecord,
    DiagnosticReplayRequest, DiagnosticStage, DownstreamFoldVerdict, DownstreamInvalidationReason,
    EffectivePolicyFingerprint, FrontendSkipBaseline, FrontendSkipBaselineModule, GenerationId,
    HirInitMode, HostLirAbiProfile, HostLirCacheKey, HostLirCacheKeyInputs, HostLirEndian,
    HostLirLoweringSettings, HostLirWireFamily, HostMirCacheKey, HostMirCacheKeyInputs,
    HostMirLoweringPolicy, ImportBindingKind, InputCaptureContext, InputRevalidationOutcome,
    InvalidationReason, LogicalModuleId, ModeAndLintPolicy, ModuleArtifactRecord,
    ModuleDiagnosticState, NegotiatedCapabilities, NormaIdentity, ObservedImport,
    POLICY_FINGERPRINT_SCHEMA_VERSION, PackageInputFingerprint, PackageInstanceId,
    PackageRouteKind, PayloadDigest, PayloadEncoding, PersistedModuleEntry,
    PersistedProviderBinding, ProducerIdentity, ProviderCarriageMode, ProviderFailureState,
    ReaderPackFingerprint, RecordedDeprecationState, RecordedScopedPolicy, ReplayedDiagnosticFact,
    Sha256Hex, SourcePolicyInputs, TRANSPORT_REUSE_SCHEMA_VERSION, TargetPolicyInputs,
    TierLoweringPolicy, TierPolicy, TierProfile, TierSchemaSpec, TransportReuseEvidence,
    TransportReuseKey, TransportReuseMissReason, TransportReuseVerdict, UnitKind, WASM_TARGET_NAME,
    WholePackageBuildOutcome, WholePackageMissReason, WholePackageReuseRequest,
    audit_plan_against_fresh_builds, capture_snapshot_from_analyzed_program_with_comptime_reads,
    compute_own_unit_wire_digest, compute_retained_provider_closure_digest,
    decide_downstream_after_republish, evaluate_combined_eligibility,
    evaluate_comptime_reuse_from_manifests, evaluate_exact_hit, evaluate_module_transport_reuse,
    evaluate_publish_eligibility, evaluate_warning_bearing_hit_eligibility, plan_invalidation,
    reader_pack_rows_digest, replay_diagnostics_for_hit,
};
use crate::library::library_cached_analysis;
use crate::test_support::{test_analysis_seams, test_mir_seams, test_temp_dir};

const EXT_MANIFEST: &str = r#"[package]
name = "ext"
version = "1.0.0"
edition = "balbus"

[library]
provider = "ext"

[paths]
source = "src"

[build]
kind = "lib"

[locale]
locale = "en"
"#;

const EXT_LIB_V1: &str = r#"+++ toml
locale = "en"
[routes]
ext_echo = "@demo/ext"

+++ faber
@ public
fn scale(signed x) → signed {
    return x * 3
}

@ answer 'ext_echo:ping'
fn ext_ping(signed x) → signed {
    return x + 10
}
"#;

const APP_MANIFEST: &str = r#"[package]
name = "app"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[dependencies]
ext = "1.0.0"

[routes]
app_ping = "@demo/app"
ext_echo = "@demo/ext"

[build]
kind = "bin"

[locale]
locale = "en"
"#;

const HELPER_EN_V1: &str = r#"+++ toml
locale = "en"
[routes]
app_ping = "@demo/app"

+++ faber
import from "ext:lib" let ext

@ public
fn compute(signed x) → signed {
    return ext.scale(x) + 1
}

@ answer 'app_ping:hi'
fn app_hi(signed x) → signed {
    return x + 1
}
"#;

const HELPER_LA_V1: &str = r#"+++ toml
locale = "la"
[routes]
app_ping = "@demo/app"

+++ faber
importa ex "ext:lib" sit ext

@ publica
functio compute(signatus x) → signatus {
    redde ext.scale(x) + 1
}

@ responsum 'app_ping:hi'
functio app_hi(signatus x) → signatus {
    redde x + 1
}
"#;

const SIBLING_V1: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
fn independent(signed x) → signed {
    return x + 7
}
"#;

const MAIN_THREE_MOD_V1: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./helper" let helper
import from "./sibling" let sibling
import from "ext:lib" let ext

@ public
fn run_total() → signed {
    return helper.compute(5) + ext.scale(2) + sibling.independent(3)
}

main {
    assert run_total() ≡ 32
}
"#;

const MAIN_TWO_LOCAL_V1: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./helper" let helper
import from "ext:lib" let ext

@ public
fn run_total() → signed {
    return helper.compute(5) + ext.scale(2)
}

main {
    assert run_total() ≡ 22
}
"#;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack")
}

fn la_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load la pack")
}

fn write_file(dir: &Path, rel: &str, content: &str) {
    let full = dir.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(full, content).expect("write fixture file");
}

fn sha256_file(path: &Path) -> String {
    let bytes = fs::read(path).expect("read file for sha256");
    handroll::sha256_hex(&bytes)
}

fn app_pkg_id() -> PackageInstanceId {
    PackageInstanceId::new("app", "1.0.0", "root").expect("app package id")
}

fn mod_id(pkg: &PackageInstanceId, rel: &str) -> LogicalModuleId {
    LogicalModuleId::new(pkg.clone(), rel).expect("logical module id")
}

fn default_norma() -> NormaIdentity {
    NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma-v0.1.0"))
        .expect("norma identity")
}

fn write_lockfile(app_root: &Path, lib_root: &Path) {
    let lib_display = lib_root.display();
    write_file(
        app_root,
        "faber.lock",
        &format!(
            "[[package]]\nname = \"ext\"\nversion = \"1.0.0\"\nsource = \"path:{lib_display}\"\npackage_root = \"{lib_display}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{lib_display}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
        ),
    );
}

fn write_matrix_package(
    root: &Path,
    helper_src: &str,
    main_src: &str,
    include_sibling: bool,
) -> (PathBuf, PathBuf, PathBuf) {
    let libhome = root.join("libhome");
    let lib_root = libhome.join("ext");
    write_file(&lib_root, "faber.toml", EXT_MANIFEST);
    write_file(&lib_root, "src/lib.fab", EXT_LIB_V1);

    let app_root = root.join("app");
    write_file(&app_root, "faber.toml", APP_MANIFEST);
    write_lockfile(&app_root, &lib_root);
    write_file(&app_root, "src/helper.fab", helper_src);
    if include_sibling {
        write_file(&app_root, "src/sibling.fab", SIBLING_V1);
    }
    write_file(&app_root, "src/main.fab", main_src);
    write_file(&app_root, "tests/golden/expected.txt", "expected-v1\n");
    (libhome, app_root, lib_root.join("src/lib.fab"))
}

fn fhir_cfg(libhome: &Path) -> Config {
    Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(libhome.to_path_buf())
        .with_device_mode(DeviceMode::Eligible)
}

fn clif_cfg(libhome: &Path, locale: LocalePack) -> Config {
    Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack(locale)
        .with_library_home(libhome.to_path_buf())
}

fn faber_outputs(program: &AnalyzedProgram) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for node in program.nodes.values() {
        let key = if node
            .analysis
            .module_identity
            .as_ref()
            .is_some_and(|id| id.package.as_deref() == Some("ext"))
        {
            "ext:lib".to_owned()
        } else if node.is_entry {
            "local:entry".to_owned()
        } else {
            node.path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_owned()
        };
        let emitted = emit_from_analyzed(
            &node.analysis.hir,
            &node.analysis.types,
            &node.analysis.interner,
        )
        .unwrap_or_else(|err| panic!("HirFaber emit failed for `{key}`: {err:?}"));
        out.insert(key, emitted.code);
    }
    out
}

fn ext_provider_faber(
    program: &AnalyzedProgram,
    lib_cache: &mut crate::library::LibraryInterfaceCache,
) -> String {
    let ext_binding = program
        .nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
        .find(|imp| imp.module.package == "ext")
        .expect("ext library import binding");
    let ext_analysis = library_cached_analysis(ext_binding, &program.library_resolver, lib_cache)
        .expect("cached ext analysis");
    emit_from_analyzed(
        &ext_analysis.hir,
        &ext_analysis.types,
        &ext_analysis.interner,
    )
    .expect("ext HirFaber emit")
    .code
}

fn find_node<'a>(program: &'a AnalyzedProgram, dir: &Path, rel: &str) -> &'a AnalyzedProgramNode {
    let expected = dir.join(rel).canonicalize().expect("canonical path");
    program
        .nodes
        .values()
        .find(|n| n.path.canonicalize().ok().as_ref() == Some(&expected))
        .unwrap_or_else(|| panic!("missing module node `{rel}`"))
}

fn const_int(program: &AnalyzedProgram, dir: &Path, rel: &str, name: &str) -> u64 {
    let node = find_node(program, dir, rel);
    let expr: &HirExpression = node
        .analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(c) if node.analysis.interner.resolve(c.name) == name => {
                Some(&c.value)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing const `{name}` in `{rel}`"));
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => *value,
        other => panic!("expected folded int literal for `{name}`, got {other:?}"),
    }
}

fn has_issue(diags: &[Diagnostic], issue: &str) -> bool {
    diags.iter().any(|diag| {
        diag.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue)
    })
}

fn baseline_policy(target_identity: &str, locale: &str) -> EffectivePolicyFingerprint {
    EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: "1.40.0".to_owned(),
            build_identity: Some("git:0123456789abcdef".to_owned()),
            features: BTreeSet::from(["hir-fhir".to_owned()]),
        },
        reader: ReaderPackFingerprint {
            locale_name: locale.to_owned(),
            rows_digest: Sha256Hex::of_bytes(format!("{locale}-rows-v1").as_bytes()),
            explicit_selection: false,
            identity_library_member_surfaces: false,
        },
        source: SourcePolicyInputs {
            edition: "balbus".to_owned(),
            edition_explicit: false,
            frontmatter: BTreeMap::from([("locale".to_owned(), locale.to_owned())]),
        },
        mode: ModeAndLintPolicy {
            command_mode: CommandMode::Build,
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
                schema_version: 1,
                provider_carriage: ProviderCarriageMode::OmitCarried,
                policy: TierPolicy::Hir {
                    host_float_widen: false,
                    init_mode: HirInitMode::Eager,
                },
            },
            wire_shape_digest: Sha256Hex::of_bytes(b"hir-wire-v1"),
            deny_kernel_tiers: false,
            deterministic_kernels: false,
            providers_none: false,
            no_fuse: false,
            preserve_imported_param_access_markers: true,
            allow_bodyless_functions: false,
            cross_module_numeric_specialize: "refuse_and_prune".to_owned(),
            device_mode: "eligible".to_owned(),
            kernel_lowering: "device".to_owned(),
            stream_chunk_bytes: None,
            extra_lowering_switches: BTreeMap::new(),
        },
        target: TargetPolicyInputs {
            target_identity: target_identity.to_owned(),
            target_explicit: true,
            plugin_compatibility: None,
            target_knobs: BTreeMap::new(),
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    }
}

fn wasm_request(carriage: ProviderCarriageMode) -> WholePackageReuseRequest {
    WholePackageReuseRequest {
        cache_enabled: true,
        target: WASM_TARGET_NAME.to_owned(),
        route: PackageRouteKind::Build,
        package_mode: true,
        provider_carriage: carriage,
        capabilities: NegotiatedCapabilities {
            protocol_version: 1,
            target: WASM_TARGET_NAME.to_owned(),
            requested_tiers: vec![TierSchemaSpec::new(ArtifactTier::Hir, 1)],
            compact_encoding: true,
            reduced_providers: carriage == ProviderCarriageMode::OmitCarried,
            package_files_v1: true,
            supports_rational: false,
            host_float_widen: false,
            plugin_compatibility: None,
            extra_facts: BTreeMap::new(),
        },
    }
}

fn sample_transport_key(source_path: &str, own_digest: &str, closure: &str) -> TransportReuseKey {
    TransportReuseKey {
        schema_version: TRANSPORT_REUSE_SCHEMA_VERSION,
        encoding: PayloadEncoding::Text,
        tier: ArtifactTier::Hir,
        hir_schema_version: 161,
        wire_shape_hash: 0x1234_5678_9abc_def0,
        host_float_widen: false,
        init_mode: HirInitMode::Eager,
        supports_rational: false,
        policy_digest: Sha256Hex::of_bytes(b"policy-v1"),
        carriage_mode: ProviderCarriageMode::OmitCarried,
        omitted_providers: BTreeSet::from(["./helper".to_owned()]),
        source_path: source_path.to_owned(),
        relative_path: source_path.to_owned(),
        local_edges: BTreeMap::from([("helper".to_owned(), "src/helper.fab".to_owned())]),
        external_providers: vec![PersistedProviderBinding {
            binding: "ext".to_owned(),
            selective: false,
            provider: "ext".to_owned(),
            module: vec!["lib".to_owned()],
            visibility: "private".to_owned(),
        }],
        own_unit_digest: Sha256Hex::of_bytes(own_digest.as_bytes()),
        retained_provider_closure_digest: Sha256Hex::of_bytes(closure.as_bytes()),
    }
}

fn sample_transport_entry(key: &TransportReuseKey, bytes: &[u8]) -> PersistedModuleEntry {
    let pkg = app_pkg_id();
    let module = LogicalModuleId::new(pkg, &key.source_path).expect("module id");
    let digest = PayloadDigest::compute(bytes, key.encoding);
    let profile = TierProfile {
        schema_version: key.hir_schema_version,
        provider_carriage: key.carriage_mode,
        policy: TierPolicy::Hir {
            host_float_widen: key.host_float_widen,
            init_mode: key.init_mode,
        },
    };
    let artifact = ModuleArtifactRecord {
        module,
        display_name: Some("module-0.fab".to_owned()),
        tier: ArtifactTier::Hir,
        profile,
        derivation_key: DerivationKey::parse(
            "test.derivation",
            Sha256Hex::of_bytes(b"deriv").as_str(),
        )
        .expect("derivation key"),
        payload_digest: digest.clone(),
        metadata_digest: None,
    };
    PersistedModuleEntry {
        source: key.source_path.clone(),
        segments: vec!["main".to_owned()],
        document: "module-0.fab".to_owned(),
        payload_digest: digest,
        artifact,
        providers: key.external_providers.clone(),
        transport_reuse: Some(TransportReuseEvidence::build(key.clone()).expect("evidence")),
        frontend_skip: None,
        comptime_reads: None,
    }
}

fn capture_diagnostic_record(
    cfg: &Config,
    dir: &Path,
    rel_files: &[&str],
    suppressed_facts_complete: bool,
) -> (DiagnosticReplayRecord, BTreeMap<String, String>) {
    let analyzed =
        analyze_package_forced_source(cfg, dir, &test_analysis_seams()).expect("analyze diag pkg");
    let producer_policy = DiagnosticReplayPolicy::from_config(cfg);

    let mut sources = BTreeMap::new();
    for rel in rel_files {
        sources.insert(
            (*rel).to_owned(),
            fs::read_to_string(dir.join(rel)).expect("read diag fixture"),
        );
    }

    let mut modules = BTreeMap::new();
    for (rel, text) in &sources {
        let mut scoped_policies = Vec::new();
        if let Ok(expected) = dir.join(rel).canonicalize()
            && let Some(node) = analyzed
                .nodes
                .values()
                .find(|n| n.path.canonicalize().ok().as_ref() == Some(&expected))
        {
            scoped_policies = node
                .analysis
                .scoped_policies
                .iter()
                .map(RecordedScopedPolicy::from_semantic)
                .collect();
        }
        modules.insert(
            rel.clone(),
            ModuleDiagnosticState {
                source_path: rel.clone(),
                source_sha256: Sha256Hex::of_bytes(text.as_bytes()),
                scoped_policies,
                deprecation: RecordedDeprecationState::build(
                    &producer_policy.edition,
                    Vec::new(),
                    text.contains("@ faber deprecated"),
                ),
            },
        );
    }

    let facts = analyzed
        .diagnostics
        .iter()
        .enumerate()
        .map(|(idx, diag)| {
            let rel_path = Path::new(&diag.file)
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|name| {
                    sources
                        .keys()
                        .find(|k| Path::new(k).file_name().and_then(|s| s.to_str()) == Some(name))
                        .cloned()
                });
            let source_text = rel_path
                .as_deref()
                .and_then(|p| sources.get(p).map(String::as_str));
            ReplayedDiagnosticFact::from_diagnostic(
                u32::try_from(idx).expect("diag idx"),
                DiagnosticStage::from_phase(diag.phase),
                diag,
                diag.severity,
                rel_path,
                source_text,
            )
        })
        .collect();

    let record = DiagnosticReplayRecord::build(
        producer_policy,
        DiagnosticPolicyScopeMode::WithScopes,
        suppressed_facts_complete,
        0,
        modules,
        ProviderFailureState::clean(),
        facts,
    )
    .expect("build DiagnosticReplayRecord");
    (record, sources)
}

fn capture_qualified_fixture(
    root: &Path,
) -> (
    AnalyzedProgram,
    crate::analyze::analyze_carried_package::QualifiedPackageSnapshot,
    phase_counts::AnalysisPhaseCounts,
    String,
) {
    let (_libhome, app_root, ext_file) =
        write_matrix_package(root, HELPER_LA_V1, MAIN_TWO_LOCAL_V1, false);
    let mut cfg = fhir_cfg(&root.join("libhome"));
    cfg.keep_authored_constants = true;

    let ((program, mut lib_cache), counts) = phase_counts::measure(|| {
        analyze_package_retaining_library_cache(&cfg, &app_root, &test_analysis_seams())
            .expect("cold analyze qualified package")
    });
    assert!(
        program.diagnostics.iter().all(|d| !d.is_error()),
        "unexpected cold errors: {:?}",
        program.diagnostics
    );

    let ext_binding = program
        .nodes
        .values()
        .flat_map(|node| node.expanded_library_imports.iter())
        .find(|imp| imp.module.package == "ext")
        .expect("ext library import binding")
        .clone();
    let ext_analysis =
        library_cached_analysis(&ext_binding, &program.library_resolver, &mut lib_cache)
            .expect("cached ext analysis")
            .clone();
    let ext_export_names: Vec<String> = ext_analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            radix_module::semantic::passes::visibility_annotation::hir_item_export_tier(
                &item.annotations,
                &ext_analysis.interner,
            )?;
            let sym = match &item.kind {
                HirItemKind::Function(f) => Some(f.name),
                HirItemKind::Struct(s) => Some(s.name),
                _ => None,
            }?;
            Some(ext_analysis.interner.resolve(sym).to_owned())
        })
        .collect();
    let provider_input = QualifiedProviderInput {
        import_path: "ext:lib".to_owned(),
        identity: InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("ext".to_owned()),
            module_path: vec!["lib".to_owned()],
        },
        analysis: ext_analysis,
        source_hash: sha256_file(&ext_file),
        locale_pack: en_pack(),
        export_names: ext_export_names,
    };

    let mut source_hashes = BTreeMap::new();
    for node in program.nodes.values() {
        source_hashes.insert(node.path.clone(), sha256_file(&node.path));
    }
    let ext_faber = emit_from_analyzed(
        &provider_input.analysis.hir,
        &provider_input.analysis.types,
        &provider_input.analysis.interner,
    )
    .expect("live ext HirFaber emit")
    .code;
    let snapshot = capture_qualified_package_snapshot(
        &program,
        Some("app".to_owned()),
        &source_hashes,
        &provider_input,
    )
    .expect("capture qualified package snapshot");
    (program, snapshot, counts, ext_faber)
}

struct MatrixCase<'a> {
    label: &'a str,
    carriage: ProviderCarriageMode,
    mutate_rel: &'a str,
    is_ext: bool,
    old: &'a str,
    new: &'a str,
    expected_fe_misses: &'a [&'a str],
    expected_tr_misses: &'a [&'a str],
    check_reason:
        &'a dyn Fn(&crate::ir_cache::InvalidationPlan, &PackageInstanceId, &LogicalModuleId),
}

fn unit_by_suffix(
    plan: &crate::ir_cache::InvalidationPlan,
    suffix: &str,
) -> (LogicalModuleId, crate::ir_cache::UnitPlan) {
    plan.units
        .iter()
        .find(|(id, _)| id.source_path.ends_with(suffix))
        .map(|(id, u)| (id.clone(), u.clone()))
        .unwrap_or_else(|| panic!("missing unit ending in `{suffix}` in plan"))
}

fn capture_decl_only_snapshot(
    pkg: PackageInstanceId,
    program: &mut AnalyzedProgram,
    library_cache: &mut crate::library::LibraryInterfaceCache,
    carriage_mode: ProviderCarriageMode,
    comptime_reads: Option<&BTreeMap<LogicalModuleId, ComptimeReadManifest>>,
) -> (
    crate::ir_cache::PackagePlanSnapshot,
    BTreeMap<LogicalModuleId, crate::ir_cache::UnitGroundTruth>,
) {
    let mut lib_decl_only = BTreeMap::new();
    for node in program.nodes.values_mut() {
        node.file_interface.device_source_bodies = None;
        for lib_binding in &node.expanded_library_imports {
            let mut iface = crate::library::library_cached_file_interface(
                lib_binding,
                &program.library_resolver,
                library_cache,
            )
            .expect("load library interface");
            iface.device_source_bodies = None;
            lib_decl_only.insert(
                lib_binding.module.interface_path.clone(),
                (lib_binding.clone(), iface),
            );
        }
    }

    let (mut snap, mut gt) = capture_snapshot_from_analyzed_program_with_comptime_reads(
        pkg,
        program,
        library_cache,
        carriage_mode,
        None,
        None,
        comptime_reads,
    )
    .expect("capture snapshot");

    // Project external library interfaces onto declaration-only summaries matching local nodes.
    for (lib_path, (lib_binding, iface)) in &lib_decl_only {
        let Some(lib_id) = snap.units.iter().find_map(|(id, u)| {
            (u.kind == UnitKind::ExternalLibrary
                && id.package.name == lib_binding.module.package
                && id.source_path == format!("{}.fab", lib_binding.module.module_path.join("/")))
            .then(|| id.clone())
        }) else {
            continue;
        };
        let summary =
            crate::ir_cache::DeclarationSummary::from_file_interface(lib_id.clone(), iface)
                .expect("lib summary");
        let freshness = crate::ir_cache::compute_semantic_digest(&summary);
        let exports: Vec<String> = summary.exports.keys().cloned().collect();
        if let Some(unit) = snap.units.get_mut(&lib_id) {
            unit.semantic_freshness = freshness.clone();
            unit.summary_eligibility = summary.eligibility.clone();
            unit.export_names = exports;
        }
        if let Some(entry) = gt.get_mut(&lib_id) {
            let mut fe = handroll::Sha256::new();
            fe.update(b"faber.ir-cache.invalidation-gt.frontend.v1\0");
            fe.update(&[2]);
            lib_id.hash_into(&mut fe);
            if let Some(d) = freshness.digest() {
                fe.update(&[1]);
                fe.update(&(d.as_str().len() as u64).to_be_bytes());
                fe.update(d.as_str().as_bytes());
            } else {
                fe.update(&[0]);
            }
            let fe_hex = Sha256Hex::parse("lib_fe", fe.finalize_hex()).expect("sha");
            let mut tr = handroll::Sha256::new();
            tr.update(b"faber.ir-cache.invalidation-gt.transport.v1\0");
            tr.update(&[2]);
            lib_id.hash_into(&mut tr);
            if let Ok(raw) = fs::read(lib_path) {
                let raw_hex = Sha256Hex::of_bytes(&raw);
                tr.update(&[1]);
                tr.update(&(raw_hex.as_str().len() as u64).to_be_bytes());
                tr.update(raw_hex.as_str().as_bytes());
            } else {
                tr.update(&[0]);
            }
            tr.update(fe_hex.as_str().as_bytes());
            entry.frontend_output_digest = fe_hex;
            entry.transport_output_digest =
                Sha256Hex::parse("lib_tr", tr.finalize_hex()).expect("sha");
        }
    }

    let sem_by_id: BTreeMap<LogicalModuleId, Option<String>> = snap
        .units
        .iter()
        .map(|(id, u)| {
            (
                id.clone(),
                u.semantic_freshness.digest().map(|d| d.as_str().to_owned()),
            )
        })
        .collect();
    let local_ids: Vec<LogicalModuleId> = snap
        .units
        .iter()
        .filter(|(_, u)| u.kind == UnitKind::LocalModule)
        .map(|(id, _)| id.clone())
        .collect();
    for id in &local_ids {
        if let Some(unit) = snap.units.get_mut(id) {
            unit.portable_hir_import_digests = unit
                .dependencies
                .iter()
                .map(|edge| sem_by_id.get(&edge.target).and_then(Clone::clone))
                .collect();
        }
    }

    (snap, gt)
}

fn assert_miss_set(
    plan: &crate::ir_cache::InvalidationPlan,
    stage: &str,
    expected: &[&str],
    fe: bool,
) {
    let actual: BTreeSet<String> = plan
        .units
        .iter()
        .filter_map(|(id, u)| {
            let hit = if fe {
                u.frontend_analysis.is_hit()
            } else {
                u.transport_serialization.is_hit()
            };
            (!hit).then(|| id.source_path.clone())
        })
        .collect();
    let expected_set: BTreeSet<String> = expected.iter().map(|s| (*s).to_owned()).collect();
    if actual != expected_set {
        let details: Vec<String> = plan
            .units
            .iter()
            .filter_map(|(id, u)| {
                let pred = if fe {
                    &u.frontend_analysis
                } else {
                    &u.transport_serialization
                };
                (!pred.is_hit()).then(|| format!("{}: {:?}", id.source_path, pred.reasons()))
            })
            .collect();
        panic!(
            "{stage} miss set mismatch (expected={expected_set:?}, actual={actual:?})\nreasons:\n{}",
            details.join("\n")
        );
    }
}

struct CachedIncrementalBaseline {
    baseline: FrontendSkipBaseline,
    blobs: BlobStore,
    baseline_faber_by_source: BTreeMap<String, String>,
    _store_dir: crate::test_support::TestDir,
}

fn build_frontend_skip_baseline(
    pkg: &PackageInstanceId,
    app_root: &Path,
    cfg: &Config,
    carriage: ProviderCarriageMode,
    policy_digest: &Sha256Hex,
) -> Option<CachedIncrementalBaseline> {
    let (base_prog, _lib_cache, Some(captured)) =
        analyze_package_capturing_frontend_skip(cfg, app_root, &test_analysis_seams(), pkg)
            .expect("capture frontend skip baseline")
    else {
        return None;
    };
    let spec = discover_package(app_root).expect("discover package for baseline");
    let observed_imports: Vec<ObservedImport> = base_prog
        .nodes
        .values()
        .flat_map(|node| {
            node.expanded_library_imports.iter().map(|imp| {
                let specifier = format!(
                    "{}:{}",
                    imp.module.package,
                    imp.module.module_path.join("/")
                );
                ObservedImport {
                    from_file: node.path.clone(),
                    specifier,
                    alias: imp.binding.clone(),
                    import_kind: if imp.selective {
                        ImportBindingKind::Selective
                    } else {
                        ImportBindingKind::Named
                    },
                }
            })
        })
        .collect();
    let input_ctx = InputCaptureContext {
        package: pkg,
        spec: &spec,
        library_resolver: &base_prog.library_resolver,
        include_proba: false,
        norma_identity: default_norma(),
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let input_fingerprint =
        PackageInputFingerprint::capture(&input_ctx).expect("capture baseline input fp");

    let store_dir = test_temp_dir("matrix-baseline-blobs");
    let blobs = BlobStore::new(store_dir.path());
    let mut modules = BTreeMap::new();
    let mut baseline_faber_by_source = BTreeMap::new();
    let mut closure_memo = BTreeMap::new();

    for (source_path, evidence) in captured.modules {
        let (mod_id, node) = base_prog
            .nodes
            .iter()
            .find(|(_, n)| {
                n.path
                    .strip_prefix(&spec.package_root)
                    .ok()
                    .and_then(|p| p.to_str())
                    .map(|s| s.replace('\\', "/"))
                    .as_deref()
                    == Some(source_path.as_str())
            })
            .unwrap_or_else(|| panic!("missing baseline node for `{source_path}`"));
        let faber = emit_from_analyzed(
            &node.analysis.hir,
            &node.analysis.types,
            &node.analysis.interner,
        )
        .unwrap_or_else(|err| panic!("baseline HirFaber emit failed for `{source_path}`: {err:?}"))
        .code;
        baseline_faber_by_source.insert(source_path.clone(), faber.clone());

        let (payload_digest, _) = blobs
            .publish_bytes(faber.as_bytes(), PayloadEncoding::Text)
            .expect("publish baseline blob");
        let content_hash = sha256_file(&node.path);
        let rel_path = node
            .path
            .strip_prefix(&spec.source_root)
            .ok()
            .and_then(|p| p.to_str())
            .map(|s| s.replace('\\', "/"))
            .unwrap_or_else(|| source_path.clone());
        let own_unit_digest =
            compute_own_unit_wire_digest(&node.analysis, &content_hash, &rel_path)
                .expect("own unit wire digest");
        let local_edges: BTreeMap<String, String> = base_prog
            .imports
            .local_edges(mod_id)
            .into_iter()
            .filter_map(|(binding, target_id)| {
                let target_node = base_prog.nodes.get(target_id)?;
                let target_rel = target_node
                    .path
                    .strip_prefix(&spec.package_root)
                    .ok()
                    .and_then(|p| p.to_str())
                    .map(|s| s.replace('\\', "/"))?;
                Some((binding.clone(), target_rel))
            })
            .collect();
        let omitted_providers: BTreeSet<String> = local_edges.keys().cloned().collect();
        let retained_provider_closure_digest = compute_retained_provider_closure_digest(
            &node.analysis.provider_units,
            Some(&omitted_providers),
            &mut closure_memo,
        )
        .expect("closure wire digest");
        let module = LogicalModuleId::new(pkg.clone(), &source_path).expect("logical module id");
        let key = TransportReuseKey {
            schema_version: TRANSPORT_REUSE_SCHEMA_VERSION,
            encoding: PayloadEncoding::Text,
            tier: ArtifactTier::Hir,
            hir_schema_version: radix_hir_fhir::SCHEMA_VERSION,
            wire_shape_hash: 0,
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
            supports_rational: false,
            policy_digest: policy_digest.clone(),
            carriage_mode: ProviderCarriageMode::OmitCarried,
            omitted_providers,
            source_path: source_path.clone(),
            relative_path: rel_path,
            local_edges,
            external_providers: evidence.external_providers.clone(),
            own_unit_digest,
            retained_provider_closure_digest,
        };
        let transport_reuse =
            TransportReuseEvidence::build(key).expect("build baseline transport evidence");
        let artifact = ModuleArtifactRecord {
            module,
            display_name: Some(source_path.clone()),
            tier: ArtifactTier::Hir,
            profile: TierProfile {
                schema_version: radix_hir_fhir::SCHEMA_VERSION,
                provider_carriage: ProviderCarriageMode::OmitCarried,
                policy: TierPolicy::Hir {
                    host_float_widen: false,
                    init_mode: HirInitMode::Eager,
                },
            },
            derivation_key: DerivationKey::parse(
                "matrix.baseline",
                Sha256Hex::of_bytes(source_path.as_bytes()).as_str(),
            )
            .expect("derivation key"),
            payload_digest,
            metadata_digest: None,
        };
        modules.insert(
            source_path,
            FrontendSkipBaselineModule {
                evidence,
                transport_reuse,
                artifact,
            },
        );
    }

    Some(CachedIncrementalBaseline {
        baseline: FrontendSkipBaseline {
            input_fingerprint,
            policy_digest: policy_digest.clone(),
            encoding: PayloadEncoding::Text,
            hir_schema_version: radix_hir_fhir::SCHEMA_VERSION,
            wire_shape_hash: 0,
            host_float_widen: false,
            carriage_mode: carriage,
            supports_rational: false,
            rational_checked: true,
            modules,
            library_facts: captured.library_facts,
            template_deps: None,
        },
        blobs,
        baseline_faber_by_source,
        _store_dir: store_dir,
    })
}

#[test]
fn matrix_implementation_signature_and_provider_body_edits() {
    let pkg = app_pkg_id();
    let helper_id = mod_id(&pkg, "src/helper.fab");

    let cases = [
        MatrixCase {
            label: "noop_omit",
            carriage: ProviderCarriageMode::OmitCarried,
            mutate_rel: "",
            is_ext: false,
            old: "",
            new: "",
            expected_fe_misses: &[],
            expected_tr_misses: &[],
            check_reason: &|_, _, _| {},
        },
        MatrixCase {
            label: "impl_only_local_helper_omit",
            carriage: ProviderCarriageMode::OmitCarried,
            mutate_rel: "src/helper.fab",
            is_ext: false,
            old: "return ext.scale(x) + 1",
            new: "return ext.scale(x) + 2",
            expected_fe_misses: &["src/helper.fab"],
            expected_tr_misses: &["src/helper.fab"],
            check_reason: &|plan, _, helper| {
                assert!(
                    plan.units[helper]
                        .frontend_analysis
                        .reasons()
                        .contains(&InvalidationReason::SourceChanged)
                );
            },
        },
        MatrixCase {
            label: "impl_only_local_helper_include",
            carriage: ProviderCarriageMode::IncludeCarried,
            mutate_rel: "src/helper.fab",
            is_ext: false,
            old: "return ext.scale(x) + 1",
            new: "return ext.scale(x) + 2",
            expected_fe_misses: &["src/helper.fab"],
            expected_tr_misses: &["src/helper.fab", "src/main.fab"],
            check_reason: &|plan, _, helper| {
                let (_, main_u) = unit_by_suffix(plan, "src/main.fab");
                assert!(main_u.frontend_analysis.is_hit());
                assert!(main_u.transport_serialization.reasons().contains(
                    &InvalidationReason::RetainedPayloadDependencyChanged {
                        provider: helper.clone(),
                    }
                ));
            },
        },
        MatrixCase {
            label: "public_sig_local_helper",
            carriage: ProviderCarriageMode::OmitCarried,
            mutate_rel: "src/helper.fab",
            is_ext: false,
            old: "return ext.scale(x) + 1\n}",
            new: "return ext.scale(x) + 1\n}\n\n@ public\nfn extra(signed y) → signed {\n    return y\n}",
            expected_fe_misses: &["src/helper.fab", "src/main.fab"],
            expected_tr_misses: &["src/helper.fab", "src/main.fab"],
            check_reason: &|plan, _, helper| {
                let (_, main_u) = unit_by_suffix(plan, "src/main.fab");
                assert!(main_u.frontend_analysis.reasons().contains(
                    &InvalidationReason::ExportedFactsChanged {
                        provider: helper.clone(),
                    }
                ));
            },
        },
        MatrixCase {
            label: "changed_external_provider_body",
            carriage: ProviderCarriageMode::OmitCarried,
            mutate_rel: "src/lib.fab",
            is_ext: true,
            old: "return x * 3",
            new: "return x * 4",
            expected_fe_misses: &["lib.fab"],
            expected_tr_misses: &["lib.fab", "src/helper.fab", "src/main.fab"],
            check_reason: &|plan, _, _| {
                let (ext_id, _) = unit_by_suffix(plan, "lib.fab");
                let (_, helper_u) = unit_by_suffix(plan, "src/helper.fab");
                let (_, main_u) = unit_by_suffix(plan, "src/main.fab");
                let (_, sibling_u) = unit_by_suffix(plan, "src/sibling.fab");
                assert_eq!(helper_u.kind, UnitKind::LocalModule);
                assert!(helper_u.frontend_analysis.is_hit());
                assert!(main_u.frontend_analysis.is_hit());
                assert!(sibling_u.frontend_analysis.is_hit());
                assert!(sibling_u.transport_serialization.is_hit());
                for consumer in [&helper_u, &main_u] {
                    assert!(consumer.transport_serialization.reasons().contains(
                        &InvalidationReason::ExternalImplementationChanged {
                            provider: ext_id.clone(),
                        }
                    ));
                    assert!(consumer.transport_serialization.reasons().contains(
                        &InvalidationReason::RetainedPayloadDependencyChanged {
                            provider: ext_id.clone(),
                        }
                    ));
                }
            },
        },
    ];

    for case in &cases {
        let tmp = test_temp_dir(&format!("matrix-{}", case.label));
        let (libhome, app_root, ext_file) =
            write_matrix_package(tmp.path(), HELPER_EN_V1, MAIN_THREE_MOD_V1, true);
        let cfg = fhir_cfg(&libhome);
        let inc_policy_digest = baseline_policy(WASM_TARGET_NAME, "en")
            .compute_digest()
            .expect("baseline policy digest");
        let inc_baseline =
            build_frontend_skip_baseline(&pkg, &app_root, &cfg, case.carriage, &inc_policy_digest)
                .expect("matrix fixture must be eligible for baseline frontend-skip capture");

        let (mut base_prog, mut base_lib) =
            analyze_package_retaining_library_cache(&cfg, &app_root, &test_analysis_seams())
                .expect("baseline analyze");
        let base_ext_faber = ext_provider_faber(&base_prog, &mut base_lib);
        let (base_snap, base_gt) = capture_decl_only_snapshot(
            pkg.clone(),
            &mut base_prog,
            &mut base_lib,
            case.carriage,
            None,
        );

        if !case.mutate_rel.is_empty() {
            let target = if case.is_ext {
                ext_file.clone()
            } else {
                app_root.join(case.mutate_rel)
            };
            let text = fs::read_to_string(&target).expect("read mutation target");
            assert!(
                text.contains(case.old),
                "case `{}`: snippet missing from {}",
                case.label,
                target.display()
            );
            fs::write(&target, text.replacen(case.old, case.new, 1)).expect("write mutation");
        }

        let (mut cur_prog, mut cur_lib) =
            analyze_package_retaining_library_cache(&cfg, &app_root, &test_analysis_seams())
                .expect("current analyze");
        let cur_ext_faber = ext_provider_faber(&cur_prog, &mut cur_lib);
        let (cur_snap, cur_gt) = capture_decl_only_snapshot(
            pkg.clone(),
            &mut cur_prog,
            &mut cur_lib,
            case.carriage,
            None,
        );

        let plan = plan_invalidation(Some(&base_snap), &cur_snap);
        let report = audit_plan_against_fresh_builds(&plan, &base_gt, &cur_gt);
        assert_eq!(
            report.total_false_positives, 0,
            "case `{}` produced false positives: {:?}",
            case.label, report.false_positive_units
        );
        assert_miss_set(
            &plan,
            &format!("{} [FE]", case.label),
            case.expected_fe_misses,
            true,
        );
        assert_miss_set(
            &plan,
            &format!("{} [TR]", case.label),
            case.expected_tr_misses,
            false,
        );
        (case.check_reason)(&plan, &pkg, &helper_id);

        // Fresh forced-source build vs REAL incremental build reusing the baseline cache/blobs.
        let fresh_prog = analyze_package_forced_source(&cfg, &app_root, &test_analysis_seams())
            .expect("fresh analyze");
        let fresh_out = faber_outputs(&fresh_prog);
        let (attempt, inc_counts) = phase_counts::measure(|| {
            analyze_package_with_frontend_skip(
                &cfg,
                &app_root,
                &test_analysis_seams(),
                &pkg,
                &inc_baseline.baseline,
                default_norma(),
            )
            .expect("incremental frontend-skip attempt")
        });
        match attempt {
            FrontendSkipAttempt::Incremental(inc_prog) => {
                assert!(
                    inc_counts.modules_skipped_frontend > 0,
                    "case `{}` incremental run must skip at least one unchanged module",
                    case.label
                );
                assert_eq!(
                    inc_prog.diagnostics.len(),
                    fresh_prog.diagnostics.len(),
                    "case `{}` incremental diagnostic count must match fresh",
                    case.label
                );
                let mut inc_out = BTreeMap::new();
                for node in inc_prog.nodes.values() {
                    match node {
                        IncrementalPackageNode::Skipped(skipped)
                        | IncrementalPackageNode::ReloadedLazy(skipped) => {
                            let bytes = match inc_baseline
                                .blobs
                                .read_verified(&skipped.artifact.payload_digest)
                                .expect("verify cached baseline blob")
                            {
                                BlobReadOutcome::Hit(bytes) => bytes,
                                other => panic!(
                                    "case `{}`: expected verified baseline blob hit for `{}`, got {other:?}",
                                    case.label, skipped.source_path
                                ),
                            };
                            let text = String::from_utf8(bytes).expect("utf8 baseline HirFaber");
                            assert_eq!(
                                text, inc_baseline.baseline_faber_by_source[&skipped.source_path],
                                "case `{}`: reused blob must match baseline HirFaber",
                                case.label
                            );
                            let key = if skipped.is_entry {
                                "local:entry".to_owned()
                            } else {
                                skipped
                                    .path
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("unknown")
                                    .to_owned()
                            };
                            inc_out.insert(key, text);
                        }
                        IncrementalPackageNode::Analyzed(analyzed) => {
                            let key = if analyzed.is_entry {
                                "local:entry".to_owned()
                            } else {
                                analyzed
                                    .path
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("unknown")
                                    .to_owned()
                            };
                            let emitted = emit_from_analyzed(
                                &analyzed.analysis.hir,
                                &analyzed.analysis.types,
                                &analyzed.analysis.interner,
                            )
                            .expect("incremental analyzed HirFaber emit")
                            .code;
                            inc_out.insert(key, emitted);
                        }
                    }
                }
                assert_eq!(
                    inc_out, fresh_out,
                    "case `{}` incremental output must match forced-source fresh build",
                    case.label
                );
                match case.label {
                    "noop_omit" => {
                        assert_eq!(inc_counts.modules_analyzed, 0);
                        assert_eq!(inc_counts.modules_skipped_frontend, 3);
                    }
                    "impl_only_local_helper_omit" => {
                        assert_eq!(inc_counts.modules_analyzed, 1);
                        assert_eq!(inc_counts.modules_skipped_frontend, 2);
                    }
                    other => panic!("unexpected incremental hit for case `{other}`"),
                }
            }
            FrontendSkipAttempt::Fallback { reason } => {
                match case.label {
                    "impl_only_local_helper_include" => {
                        assert_eq!(
                            reason,
                            crate::ir_cache::FrontendSkipMissReason::PolicyMismatch
                        );
                    }
                    "public_sig_local_helper" => {}
                    "changed_external_provider_body" => {
                        assert!(
                            matches!(
                                reason,
                                crate::ir_cache::FrontendSkipMissReason::ExternalInputsChanged { .. }
                            ),
                            "expected ExternalInputsChanged for external body edit, got {reason:?}"
                        );
                    }
                    other => panic!(
                        "case `{other}` expected incremental reuse, got fallback: {reason:?}"
                    ),
                }
                assert_eq!(faber_outputs(&cur_prog), fresh_out);
                assert_eq!(
                    cur_prog.diagnostics.len(),
                    fresh_prog.diagnostics.len(),
                    "case `{}` fallback diagnostic count must match fresh",
                    case.label
                );
            }
        }
        let base_out = faber_outputs(&base_prog);
        let cur_out = faber_outputs(&cur_prog);
        assert_eq!(
            cur_out, fresh_out,
            "case `{}` current output must match fresh",
            case.label
        );
        assert_eq!(
            base_out["sibling.fab"], cur_out["sibling.fab"],
            "case `{}` must keep unaffected sibling output identical",
            case.label
        );
        if case.mutate_rel.is_empty() {
            assert_eq!(base_out, cur_out);
            assert_eq!(base_ext_faber, cur_ext_faber);
        } else if case.is_ext {
            assert_eq!(
                base_out, cur_out,
                "case `{}`: external body-only edit must not alter local HirFaber outputs",
                case.label
            );
            assert_ne!(
                base_ext_faber, cur_ext_faber,
                "case `{}`: external provider HirFaber output must reflect body edit",
                case.label
            );
        } else {
            assert_ne!(
                base_out, cur_out,
                "case `{}` expected changed local module output",
                case.label
            );
            assert_eq!(base_ext_faber, cur_ext_faber);
        }
    }

    // Breaking public return type change: fresh and baseline-backed incremental agree on caller error diagnostics.
    let tmp = test_temp_dir("matrix-breaking-sig");
    let (libhome, app_root, _) =
        write_matrix_package(tmp.path(), HELPER_EN_V1, MAIN_THREE_MOD_V1, true);
    let cfg = fhir_cfg(&libhome);
    let breaking_policy_digest = baseline_policy(WASM_TARGET_NAME, "en")
        .compute_digest()
        .expect("breaking baseline policy digest");
    let breaking_baseline = build_frontend_skip_baseline(
        &pkg,
        &app_root,
        &cfg,
        ProviderCarriageMode::OmitCarried,
        &breaking_policy_digest,
    )
    .expect("breaking fixture must be eligible for baseline capture");
    let broken_helper = HELPER_EN_V1.replace(
        "fn compute(signed x) → signed {\n    return ext.scale(x) + 1\n}",
        "fn compute(signed x) → bool {\n    return x ≻ 0\n}",
    );
    write_file(&app_root, "src/helper.fab", &broken_helper);
    let fresh_diags = match analyze_package_forced_source(&cfg, &app_root, &test_analysis_seams()) {
        Ok(prog) => prog.diagnostics,
        Err(diags) => diags,
    };
    let inc_diags = match analyze_package_with_frontend_skip(
        &cfg,
        &app_root,
        &test_analysis_seams(),
        &pkg,
        &breaking_baseline.baseline,
        default_norma(),
    ) {
        Ok(FrontendSkipAttempt::Incremental(inc_prog)) => inc_prog.diagnostics,
        Ok(FrontendSkipAttempt::Fallback { .. }) => {
            match analyze_package_retaining_library_cache(&cfg, &app_root, &test_analysis_seams()) {
                Ok((prog, _)) => prog.diagnostics,
                Err(diags) => diags,
            }
        }
        Err(diags) => diags,
    };
    let fresh_err_ids: Vec<_> = fresh_diags
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect();
    let inc_err_ids: Vec<_> = inc_diags
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect();
    assert!(!fresh_err_ids.is_empty(), "breaking sig must emit error");
    assert_eq!(fresh_err_ids, inc_err_ids);
}

#[test]
fn matrix_compile_time_reads_and_downstream_republication() {
    let tmp = test_temp_dir("matrix-comptime");
    let dir = tmp.path();
    let pkg = PackageInstanceId::new("comptime_app", "0.1.0", "root").expect("pkg");
    let cfg = clif_cfg(dir, en_pack());
    let seams = test_mir_seams();

    let prov_v1 = "@ public\nfn leaf() → signed { return 5 }\n";
    let fold_src = "import from \"./provider\" p\n\
                    @ public\nconst signed ANSWER = comptime {\n    return p.leaf() + 10\n}\n";
    let sibling_src = "@ public\nfn untouched() → signed { return 99 }\n";
    let main_src = "import from \"./fold\" f\n\
                    import from \"./sibling\" s\n\
                    const signed TOP = f.ANSWER\n\
                    main { assert TOP + s.untouched() ≡ 114 }\n";

    write_file(dir, "provider.fab", prov_v1);
    write_file(dir, "fold.fab", fold_src);
    write_file(dir, "sibling.fab", sibling_src);
    write_file(dir, "main.fab", main_src);

    let capture = |dir: &Path| -> (
        AnalyzedProgram,
        BTreeMap<LogicalModuleId, ComptimeReadManifest>,
    ) {
        let (prog, _, reads) =
            analyze_package_capturing_comptime_reads(&cfg, dir, &seams.analysis, &pkg)
                .expect("capture comptime");
        (prog, reads)
    };
    let fold_manifest = |reads: &BTreeMap<LogicalModuleId, ComptimeReadManifest>| {
        reads
            .values()
            .find(|m| m.module.source_path.ends_with("fold.fab"))
            .expect("fold manifest")
            .clone()
    };

    let (base_prog, base_reads) = capture(dir);
    assert_eq!(const_int(&base_prog, dir, "main.fab", "TOP"), 15);
    let base_fold = fold_manifest(&base_reads);
    assert!(base_fold.is_complete());

    // 3a: Unrelated helper added in provider => Unchanged + SkipPermitted.
    let prov_unrelated =
        "@ public\nfn leaf() → signed { return 5 }\n\n@ public\nfn extra() → signed { return 1 }\n";
    write_file(dir, "provider.fab", prov_unrelated);
    let (u_prog, u_reads) = capture(dir);
    let u_fold = fold_manifest(&u_reads);
    assert_eq!(const_int(&u_prog, dir, "main.fab", "TOP"), 15);
    assert_eq!(
        evaluate_comptime_reuse_from_manifests(Some(&base_fold), &u_fold, false),
        ComptimeReuseVerdict::Unchanged
    );
    assert!(matches!(
        decide_downstream_after_republish(&base_fold, &u_fold),
        DownstreamFoldVerdict::SkipPermitted { .. }
    ));

    // 3b: Semantically equivalent body edit in provider => MustReevaluate, SkipPermitted.
    let (mut v1_prog_lib, mut v1_lib) =
        analyze_package_retaining_library_cache(&cfg, dir, &seams.analysis).expect("v1 lib");
    let (v1_snap, v1_gt) = capture_decl_only_snapshot(
        pkg.clone(),
        &mut v1_prog_lib,
        &mut v1_lib,
        ProviderCarriageMode::OmitCarried,
        Some(&base_reads),
    );
    write_file(
        dir,
        "provider.fab",
        "@ public\nfn leaf() → signed { return 2 + 3 }\n",
    );
    let (eq_prog, eq_reads) = capture(dir);
    let eq_fold = fold_manifest(&eq_reads);
    assert_eq!(const_int(&eq_prog, dir, "main.fab", "TOP"), 15);
    match evaluate_comptime_reuse_from_manifests(Some(&base_fold), &eq_fold, false) {
        ComptimeReuseVerdict::MustReevaluate { reasons } => {
            assert!(
                reasons
                    .iter()
                    .any(|r| matches!(r, ComptimeReevaluateReason::BodyReadChanged { .. })),
                "expected BodyReadChanged, got {reasons:?}"
            );
        }
        other => panic!("expected MustReevaluate on body edit, got {other:?}"),
    }
    assert!(matches!(
        decide_downstream_after_republish(&base_fold, &eq_fold),
        DownstreamFoldVerdict::SkipPermitted { .. }
    ));

    // 3c: Value-changing body edit in provider => MustReevaluate + MustInvalidate + plan agrees.
    let (mut base_prog_lib, mut base_lib) =
        analyze_package_retaining_library_cache(&cfg, dir, &seams.analysis).expect("base lib");
    let (base_snap, base_gt) = capture_decl_only_snapshot(
        pkg.clone(),
        &mut base_prog_lib,
        &mut base_lib,
        ProviderCarriageMode::OmitCarried,
        Some(&eq_reads),
    );
    let eq_plan = plan_invalidation(Some(&v1_snap), &base_snap);
    assert_eq!(
        audit_plan_against_fresh_builds(&eq_plan, &v1_gt, &base_gt).total_false_positives,
        0
    );
    let (_, eq_main_u) = unit_by_suffix(&eq_plan, "main.fab");
    assert!(
        eq_main_u.frontend_analysis.is_hit(),
        "semantic-preserving comptime fold republish must keep downstream main.fab FE Hit: {:?}",
        eq_main_u.frontend_analysis.reasons()
    );

    write_file(
        dir,
        "provider.fab",
        "@ public\nfn leaf() → signed { return 10 }\n",
    );
    let (chg_prog, chg_reads) = capture(dir);
    let chg_fold = fold_manifest(&chg_reads);
    let fresh_chg = analyze_package_forced_source(&cfg, dir, &seams.analysis).expect("fresh chg");
    assert_eq!(const_int(&chg_prog, dir, "main.fab", "TOP"), 20);
    assert_eq!(const_int(&fresh_chg, dir, "main.fab", "TOP"), 20);
    assert!(matches!(
        decide_downstream_after_republish(&eq_fold, &chg_fold),
        DownstreamFoldVerdict::MustInvalidate {
            reason: DownstreamInvalidationReason::FoldedValueChanged { .. },
        }
    ));

    let (mut chg_prog_lib, mut chg_lib) =
        analyze_package_retaining_library_cache(&cfg, dir, &seams.analysis).expect("chg lib");
    let (chg_snap, chg_gt) = capture_decl_only_snapshot(
        pkg.clone(),
        &mut chg_prog_lib,
        &mut chg_lib,
        ProviderCarriageMode::OmitCarried,
        Some(&chg_reads),
    );
    let plan = plan_invalidation(Some(&base_snap), &chg_snap);
    let report = audit_plan_against_fresh_builds(&plan, &base_gt, &chg_gt);
    assert_eq!(report.total_false_positives, 0);
    let (fold_id, _) = unit_by_suffix(&plan, "fold.fab");
    let (_, main_u) = unit_by_suffix(&plan, "main.fab");
    let (_, sibling_u) = unit_by_suffix(&plan, "sibling.fab");
    assert!(main_u.frontend_analysis.reasons().contains(
        &InvalidationReason::ExportedFactsChanged {
            provider: fold_id.clone(),
        }
    ));
    assert!(sibling_u.frontend_analysis.is_hit());

    // 3d: Unknown / untracked read forces fail-closed ClosureInvalidation & ConservativeMiss.
    let unknown_verdict = ComptimeReuseVerdict::ClosureInvalidation {
        reasons: vec![ComptimeUnknownReadReason::DynamicOrUntrackedRead {
            module: "fold.fab".to_owned(),
            detail: "synthetic untracked read".to_owned(),
        }],
    };
    let decision = evaluate_combined_eligibility(&crate::ir_cache::CombinedInputs {
        comptime: Some(&unknown_verdict),
        ..crate::ir_cache::CombinedInputs::default()
    });
    assert!(matches!(
        decision,
        crate::ir_cache::CombinedDecision::ConservativeMiss { ref reasons }
        if reasons.iter().any(|r| matches!(r, CombinedMissReason::ComptimeClosureInvalidation { .. }))
    ));
}

#[path = "hir_invalidation_matrix_replay_test.rs"]
mod replay;
