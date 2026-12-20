//! End-to-end CLI integration tests for `faber ir` (`J2` dual export/strip and `J3` standalone export, `#615`).
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use radix::module::codegen::Target;
use radix::module::driver::{Config, load_portable_hir_document, split_frontmatter};
use radix::module::hir::serialize::from_analyzed_with_omitted_providers;
use radix::program::analyze::analyze_package;
use radix::program::discovery::discover_package;
use radix::program::ir_cache::{
    ArtifactTier, CommandMode, DiagnosticCapPolicy, EffectivePolicyFingerprint, HirInitMode,
    ImportBindingKind, InputCaptureContext, LogicalModuleId, ModeAndLintPolicy,
    NegotiatedCapabilities, NormaIdentity, ObservedImport, POLICY_FINGERPRINT_SCHEMA_VERSION,
    PackageInputFingerprint, PackageInstanceId, PackageLinkKind, PackageLinkRecord,
    PackageRouteKind, PayloadDigest, PayloadEncoding, PreflightAdmissionFacts, ProducerIdentity,
    ProviderCarriageMode, ReaderPackFingerprint, STORE_V2_RELATIVE_ROOT, Sha256Hex,
    SourcePolicyInputs, TargetPolicyInputs, TierLoweringPolicy, TierPolicy, TierProfile,
    TierSchemaSpec, ValidatedModuleDocument, ValidatedPackagePublishInput, WASM_TARGET_NAME,
    WholePackageBuildOutcome, WholePackageReuseRequest, inspect_signature_trailer,
    publish_validated_package,
};
use radix::program::library::LibraryResolver;

const SAMPLE_SIG_PAYLOAD: &str = "version = 1\nkey = \"faber-test-key\"\nrole = \"publisher\"\ncreated = \"2026-12-20T00:00:00Z\"\nsignature = \"AAAA\"\n";

fn run_faber(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(args)
        .env_remove("FABER_IR_CACHE")
        .env_remove("FABER_IR_CACHE_BYPASS")
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber binary")
}

fn make_signed_doc(unsigned: &str, eol: &str) -> String {
    let digest = handroll::sha256_hex(unsigned.as_bytes());
    format!(
        "{unsigned}{eol}+++ signature ed25519 sha256:{digest}{eol}{}",
        SAMPLE_SIG_PAYLOAD.replace('\n', eol)
    )
}

fn collect_store_snapshot(root: &Path) -> BTreeMap<PathBuf, (u64, String)> {
    let mut entries = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        for item in read_dir {
            let item = item.expect("dir entry");
            let path = item.path();
            let meta = fs::symlink_metadata(&path).expect("metadata");
            if meta.is_dir() {
                stack.push(path);
            } else {
                let rel = path.strip_prefix(root).expect("strip prefix").to_path_buf();
                let sha = handroll::sha256_hex(&fs::read(&path).expect("read store file"));
                entries.insert(rel, (meta.len(), sha));
            }
        }
    }
    entries
}

fn test_seams() -> radix::program::analyze::AnalysisSeams {
    faber_cli::package::faber_analysis_seams()
}

fn publish_reduced_nested_package(pkg_root: &Path, smuggle_local_provider: bool) {
    let files = [
        (
            "src/main.fab",
            concat!(
                "import from \"./a/branch\" let branch_a\n",
                "import from \"./b/branch\" let branch_b\n",
                "main {\n",
                "    let int sum ← branch_a.get_a() + branch_b.get_b()\n",
                "    assert sum ≡ 30\n",
                "}\n",
            ),
            vec!["main".to_owned()],
        ),
        (
            "src/a/branch.fab",
            "import from \"./util\" let util\n@ public\nfn get_a() → int { return util.val() }\n",
            vec!["a".to_owned(), "branch".to_owned()],
        ),
        (
            "src/b/branch.fab",
            "import from \"./util\" let util\n@ public\nfn get_b() → int { return util.val() }\n",
            vec!["b".to_owned(), "branch".to_owned()],
        ),
        (
            "src/a/util.fab",
            "@ public\nfn val() → int { return 11 }\n",
            vec!["a".to_owned(), "util".to_owned()],
        ),
        (
            "src/b/util.fab",
            "@ public\nfn val() → int { return 19 }\n",
            vec!["b".to_owned(), "util".to_owned()],
        ),
    ];
    let imports = [
        ("src/main.fab", "./a/branch", "branch_a", "src/a/branch.fab"),
        ("src/main.fab", "./b/branch", "branch_b", "src/b/branch.fab"),
        ("src/a/branch.fab", "./util", "util", "src/a/util.fab"),
        ("src/b/branch.fab", "./util", "util", "src/b/util.fab"),
    ];

    fs::create_dir_all(pkg_root.join("src/a")).expect("mkdir a");
    fs::create_dir_all(pkg_root.join("src/b")).expect("mkdir b");
    let manifest = concat!(
        "[package]\n",
        "name = \"standalone_cli_demo\"\n",
        "version = \"0.1.0\"\n",
        "edition = \"balbus\"\n\n",
        "[paths]\n",
        "source = \"src\"\n",
        "entry = \"main.fab\"\n",
    );
    fs::write(pkg_root.join("faber.toml"), manifest).expect("write manifest");
    for (rel, content, _) in &files {
        fs::write(pkg_root.join(rel), content).expect("write module");
    }

    let config = Config::default().with_target(Target::HirFhir);
    let analyzed = analyze_package(&config, &pkg_root.join("src/main.fab"), &test_seams())
        .expect("analyze package");
    let spec = discover_package(&pkg_root.join("faber.toml")).expect("discover package");
    let pkg_id = PackageInstanceId::new("standalone_cli_demo", "0.1.0", "root").expect("pkg id");
    let resolver = LibraryResolver::with_optional_home(None);
    let observed_imports: Vec<ObservedImport> = imports
        .iter()
        .map(|(from_rel, specifier, alias, _)| ObservedImport {
            from_file: pkg_root.join(from_rel),
            specifier: (*specifier).to_owned(),
            alias: (*alias).to_owned(),
            import_kind: ImportBindingKind::Named,
        })
        .collect();
    let norma = NormaIdentity::new("0.1.0", "embedded", Sha256Hex::of_bytes(b"norma-v0.1.0"))
        .expect("norma id");
    let capture_ctx = InputCaptureContext {
        package: &pkg_id,
        spec: &spec,
        library_resolver: &resolver,
        include_proba: false,
        norma_identity: norma,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let initial_input = PackageInputFingerprint::capture(&capture_ctx).expect("capture input");

    let reuse_request = WholePackageReuseRequest {
        cache_enabled: true,
        target: WASM_TARGET_NAME.to_owned(),
        route: PackageRouteKind::Build,
        package_mode: true,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        capabilities: NegotiatedCapabilities {
            protocol_version: 1,
            target: WASM_TARGET_NAME.to_owned(),
            requested_tiers: vec![TierSchemaSpec::new(
                ArtifactTier::Hir,
                radix_hir_fhir::SCHEMA_VERSION,
            )],
            compact_encoding: true,
            reduced_providers: true,
            package_files_v1: true,
            supports_rational: false,
            host_float_widen: false,
            plugin_compatibility: Some("faber-emit-wasm@0.4.0".to_owned()),
            extra_facts: BTreeMap::new(),
        },
    };
    let policy = EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: "1.34.0".to_owned(),
            build_identity: Some("git:0123456789abcdef".to_owned()),
            features: std::collections::BTreeSet::from(["hir-fhir".to_owned()]),
        },
        reader: ReaderPackFingerprint {
            locale_name: "en".to_owned(),
            rows_digest: Sha256Hex::of_bytes(b"en-rows-v1"),
            explicit_selection: false,
            identity_library_member_surfaces: false,
        },
        source: SourcePolicyInputs {
            edition: "balbus".to_owned(),
            edition_explicit: false,
            frontmatter: BTreeMap::new(),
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
                schema_version: radix_hir_fhir::SCHEMA_VERSION,
                provider_carriage: ProviderCarriageMode::OmitCarried,
                policy: TierPolicy::Hir {
                    host_float_widen: false,
                    init_mode: HirInitMode::Eager,
                },
            },
            wire_shape_digest: Sha256Hex::of_bytes(b"hir-wire"),
            omit_mir_edge_guard: false,
            deny_kernel_tiers: false,
            deterministic_kernels: false,
            providers_none: false,
            no_fuse: false,
            preserve_imported_param_access_markers: false,
            allow_bodyless_functions: false,
            cross_module_numeric_specialize: "default".to_owned(),
            device_mode: "explicit".to_owned(),
            kernel_lowering: "device".to_owned(),
            stream_chunk_bytes: None,
            extra_lowering_switches: BTreeMap::new(),
        },
        target: TargetPolicyInputs {
            target_identity: WASM_TARGET_NAME.to_owned(),
            target_explicit: true,
            plugin_compatibility: Some("faber-emit-wasm@0.4.0".to_owned()),
            target_knobs: BTreeMap::new(),
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    };
    let profile = policy.tier_lowering.profile.clone();

    let mut emitted_module_digests = BTreeMap::new();
    let mut modules = Vec::new();
    for (idx, (rel, _, segments)) in files.iter().enumerate() {
        let node = &analyzed
            .node_by_path(&pkg_root.join(rel))
            .expect("node")
            .1
            .analysis;
        let omitted: std::collections::BTreeSet<String> =
            if smuggle_local_provider && *rel == "src/main.fab" {
                std::collections::BTreeSet::new()
            } else {
                node.provider_units
                    .iter()
                    .map(|(key, _)| key.to_owned())
                    .collect()
            };
        let mut artifact = from_analyzed_with_omitted_providers(node, "", rel, &omitted);
        artifact.analysis_stamp = 0;
        let sexp = radix_hir_fhir::encode_sexp(&artifact).expect("encode sexp");
        let digest = radix::module::driver::portable_hir_payload_digest(&sexp);
        let doc = format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:{digest}\n{sexp}");
        let bytes = doc.into_bytes();
        let payload_digest = PayloadDigest::compute(&bytes, PayloadEncoding::Text);
        emitted_module_digests.insert((*rel).to_owned(), payload_digest);
        modules.push(ValidatedModuleDocument {
            source_path: (*rel).to_owned(),
            segments: segments.clone(),
            document_name: format!("module-{idx}.fab"),
            bytes,
            encoding: PayloadEncoding::Text,
            profile: profile.clone(),
            providers: Vec::new(),
            transport_reuse: None,
            frontend_skip: None,
            comptime_reads: None,
        });
    }

    let links: Vec<PackageLinkRecord> = imports
        .iter()
        .map(|(from_rel, _, alias, target_rel)| PackageLinkRecord {
            from_module: LogicalModuleId::new(pkg_id.clone(), *from_rel).expect("from id"),
            binding: (*alias).to_owned(),
            target_module: LogicalModuleId::new(pkg_id.clone(), *target_rel).expect("target id"),
            kind: PackageLinkKind::Local,
        })
        .collect();

    let publish_input = ValidatedPackagePublishInput {
        package_name: "standalone_cli_demo".to_owned(),
        package_kind: Some("bin".to_owned()),
        manifest_toml: Some(manifest.to_owned()),
        entry: Some("src/main.fab".to_owned()),
        modules,
        links,
        admission: PreflightAdmissionFacts {
            warning_free: true,
            error_count: 0,
            warning_count: 0,
            hir_validated: true,
            rational_checked: true,
            rational_supported: false,
            target_admission_passed: true,
            output_collision_checked: true,
            emitted_module_digests,
        },
        frontend_skip_library_facts: None,
    };

    let store = radix::program::ir_cache::GenerationStore::for_v2_route(
        pkg_root.join(STORE_V2_RELATIVE_ROOT),
        radix::program::ir_cache::V2HeadRoute::wasm_build(),
    );
    publish_validated_package(
        &store,
        &reuse_request,
        &initial_input,
        &capture_ctx,
        &policy,
        &policy,
        &WholePackageBuildOutcome::clean(),
        &publish_input,
    )
    .expect("publish validated package");
}

#[test]
fn ir_export_dual_and_strip_round_trip_bytes_and_determinism() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cases: [(&str, &[u8]); 5] = [
        ("lf.fab", b"main {\n    let int x \xe2\x86\x90 1\n    assert x \xe2\x89\xa1 1\n}\n"),
        ("no_nl.fab", b"main {}"),
        (
            "crlf_comments.fab",
            b"+++ faber\r\n# keep comment\r\nmain {\r\n    let int x \xe2\x86\x90 2\r\n    assert x \xe2\x89\xa1 2\r\n}\r\n\r\n+++ text stdout\r\nok\r\n",
        ),
        (
            "leading_comment.fab",
            b"# leading comment\nmain {\n    assert 1 \xe2\x89\xa1 1\n}\n",
        ),
        (
            "utf8_literal.fab",
            "fn id(string s) → string { return s }\nmain {\n    id(«αβγ — café»)\n}\n".as_bytes(),
        ),
    ];

    for (name, authored_bytes) in cases {
        let src = dir.path().join(name);
        let dual_a = dir.path().join(format!("{name}.dual_a.fab"));
        let dual_b = dir.path().join(format!("{name}.dual_b.fab"));
        let rev_a = dir.path().join(format!("{name}.rev_a.json"));
        let restored = dir.path().join(format!("{name}.restored.fab"));
        fs::write(&src, authored_bytes).expect("write source");

        let out_a = run_faber(&[
            "ir",
            "export-dual",
            src.to_str().expect("utf-8"),
            "-o",
            dual_a.to_str().expect("utf-8"),
            "--reversal",
            rev_a.to_str().expect("utf-8"),
        ]);
        assert!(
            out_a.status.success(),
            "export-dual failed for {name}: {}",
            String::from_utf8_lossy(&out_a.stderr)
        );
        // Authored source untouched.
        assert_eq!(fs::read(&src).expect("read src"), authored_bytes);

        let out_b = run_faber(&[
            "ir",
            "export-dual",
            src.to_str().expect("utf-8"),
            "-o",
            dual_b.to_str().expect("utf-8"),
            "--full-original",
        ]);
        assert!(
            out_b.status.success(),
            "second export-dual failed for {name}: {}",
            String::from_utf8_lossy(&out_b.stderr)
        );
        // Deterministic re-export byte equality.
        assert_eq!(
            fs::read(&dual_a).expect("read dual_a"),
            fs::read(&dual_b).expect("read dual_b"),
            "export-dual must be byte-identical across runs for {name}"
        );

        let dual_text = fs::read_to_string(&dual_a).expect("read dual text");
        let split = split_frontmatter(&dual_text).expect("dual splits cleanly");
        let hir_section = split.hir_section().expect("hir section");
        assert!(hir_section.digest.is_some());
        let decoded =
            radix_hir_fhir::decode_sexp(hir_section.content).expect("decode dual HIR payload");
        radix_hir_fhir::validate_hir_artifact(&decoded).expect("strict dual HIR validation");
        assert!(!decoded.portable_policy.is_empty());

        let check_dual = run_faber(&["check", dual_a.to_str().expect("utf-8")]);
        assert!(
            check_dual.status.success(),
            "check failed on exported dual {name}: {}",
            String::from_utf8_lossy(&check_dual.stderr)
        );

        // Strip without --reversal fails closed.
        let missing_rev_out = dir.path().join(format!("{name}.no_rev.fab"));
        let strip_no_rev = run_faber(&[
            "ir",
            "strip-dual",
            dual_a.to_str().expect("utf-8"),
            "-o",
            missing_rev_out.to_str().expect("utf-8"),
        ]);
        assert!(!strip_no_rev.status.success());
        assert!(!missing_rev_out.exists());

        // Strip with --reversal recovers byte-for-byte original.
        let dual_before = fs::read(&dual_a).expect("read dual before strip");
        let strip_ok = run_faber(&[
            "ir",
            "strip-dual",
            dual_a.to_str().expect("utf-8"),
            "-o",
            restored.to_str().expect("utf-8"),
            "--reversal",
            rev_a.to_str().expect("utf-8"),
        ]);
        assert!(
            strip_ok.status.success(),
            "strip-dual failed for {name}: {}",
            String::from_utf8_lossy(&strip_ok.stderr)
        );
        assert_eq!(fs::read(&restored).expect("read restored"), authored_bytes);
        assert_eq!(fs::read(&dual_a).expect("dual untouched"), dual_before);
    }
}

#[test]
fn ir_export_dual_and_strip_refuse_in_place_links_signed_dest_and_tampering() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src.fab");
    let sym = dir.path().join("sym_to_src.fab");
    let hard = dir.path().join("hard_to_src.fab");
    let dual = dir.path().join("dual.fab");
    let rev = dir.path().join("rev.json");
    let dual_sym = dir.path().join("sym_to_dual.fab");
    let dual_hard = dir.path().join("hard_to_dual.fab");
    let signed_dest = dir.path().join("signed_dest.fab");

    let src_bytes = b"main {\n    let int x \xe2\x86\x90 42\n    assert x \xe2\x89\xa1 42\n}\n";
    fs::write(&src, src_bytes).expect("write src");
    symlink(&src, &sym).expect("symlink src");
    fs::hard_link(&src, &hard).expect("hardlink src");
    let signed_dest_text = make_signed_doc("main {}\n", "\n");
    fs::write(&signed_dest, &signed_dest_text).expect("write signed dest");

    for bad_out in [&src, &sym, &hard, &signed_dest] {
        let res = run_faber(&[
            "ir",
            "export-dual",
            src.to_str().expect("utf-8"),
            "-o",
            bad_out.to_str().expect("utf-8"),
        ]);
        assert!(!res.status.success());
    }
    assert_eq!(fs::read(&src).expect("src untouched"), src_bytes);
    assert_eq!(
        fs::read_to_string(&signed_dest).expect("signed dest untouched"),
        signed_dest_text
    );

    // Reversal sidecar aliasing source is refused without creating dual output.
    let bad_rev = run_faber(&[
        "ir",
        "export-dual",
        src.to_str().expect("utf-8"),
        "-o",
        dual.to_str().expect("utf-8"),
        "--reversal",
        src.to_str().expect("utf-8"),
    ]);
    assert!(!bad_rev.status.success());
    assert!(!dual.exists());
    assert_eq!(fs::read(&src).expect("src untouched"), src_bytes);

    // Valid export to test strip refusals.
    let ok = run_faber(&[
        "ir",
        "export-dual",
        src.to_str().expect("utf-8"),
        "-o",
        dual.to_str().expect("utf-8"),
        "--reversal",
        rev.to_str().expect("utf-8"),
    ]);
    assert!(ok.status.success());
    let dual_bytes = fs::read(&dual).expect("read dual");
    symlink(&dual, &dual_sym).expect("symlink dual");
    fs::hard_link(&dual, &dual_hard).expect("hardlink dual");

    for bad_out in [&dual, &dual_sym, &dual_hard, &signed_dest] {
        let res = run_faber(&[
            "ir",
            "strip-dual",
            dual.to_str().expect("utf-8"),
            "-o",
            bad_out.to_str().expect("utf-8"),
            "--reversal",
            rev.to_str().expect("utf-8"),
        ]);
        assert!(!res.status.success());
    }
    assert_eq!(fs::read(&dual).expect("dual untouched"), dual_bytes);
    assert_eq!(
        fs::read_to_string(&signed_dest).expect("signed dest untouched"),
        signed_dest_text
    );

    // Tampered dual document fails closed.
    let tampered = dir.path().join("tampered.fab");
    let tampered_out = dir.path().join("tampered_out.fab");
    let tampered_text = String::from_utf8(dual_bytes)
        .expect("utf-8")
        .replace("42", "99");
    fs::write(&tampered, tampered_text).expect("write tampered");
    let strip_tampered = run_faber(&[
        "ir",
        "strip-dual",
        tampered.to_str().expect("utf-8"),
        "-o",
        tampered_out.to_str().expect("utf-8"),
        "--reversal",
        rev.to_str().expect("utf-8"),
    ]);
    assert!(!strip_tampered.status.success());
    assert!(!tampered_out.exists());

    // Replace-existing refusal vs opt-in exact round trip.
    let replace_denied = dir.path().join("replace_denied.fab");
    let res_denied = run_faber(&[
        "ir",
        "export-dual",
        dual.to_str().expect("utf-8"),
        "-o",
        replace_denied.to_str().expect("utf-8"),
    ]);
    assert!(!res_denied.status.success());
    assert!(!replace_denied.exists());

    let replaced = dir.path().join("replaced.fab");
    let replace_rev = dir.path().join("replace_rev.json");
    let restored_dual = dir.path().join("restored_dual.fab");
    let res_replaced = run_faber(&[
        "ir",
        "export-dual",
        dual.to_str().expect("utf-8"),
        "-o",
        replaced.to_str().expect("utf-8"),
        "--reversal",
        replace_rev.to_str().expect("utf-8"),
        "--replace-existing",
    ]);
    assert!(
        res_replaced.status.success(),
        "replace-existing failed: {}",
        String::from_utf8_lossy(&res_replaced.stderr)
    );
    let res_restore = run_faber(&[
        "ir",
        "strip-dual",
        replaced.to_str().expect("utf-8"),
        "-o",
        restored_dual.to_str().expect("utf-8"),
        "--reversal",
        replace_rev.to_str().expect("utf-8"),
    ]);
    assert!(res_restore.status.success());
    assert_eq!(
        fs::read(&restored_dual).expect("restored dual"),
        fs::read(&dual).expect("original dual")
    );
}

#[test]
fn ir_export_dual_complete_carriage_and_bad_from_ir_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let helper = dir.path().join("helper.fab");
    let main_file = dir.path().join("main.fab");
    let dual = dir.path().join("dual.fab");
    let bad_wasm = dir.path().join("bad.wasm");
    let bad_out = dir.path().join("bad_out.fab");
    let stripped_ir = dir.path().join("stripped_ir.fab");
    let stripped_out = dir.path().join("stripped_out.fab");

    fs::write(&helper, "@ public\nfn answer() → int { return 7 }\n").expect("write helper");
    let main_src =
        "import from \"./helper\" let helper\nmain {\n    assert helper.answer() ≡ 7\n}\n";
    fs::write(&main_file, main_src).expect("write main");

    let ok = run_faber(&[
        "ir",
        "export-dual",
        main_file.to_str().expect("utf-8"),
        "-o",
        dual.to_str().expect("utf-8"),
    ]);
    assert!(
        ok.status.success(),
        "dual export with local provider failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let dual_text = fs::read_to_string(&dual).expect("read dual");
    let split = split_frontmatter(&dual_text).expect("split dual");
    let decoded = radix_hir_fhir::decode_sexp(split.hir_section().expect("hir").content)
        .expect("decode dual sexp");
    assert!(decoded.provider_units.contains_key("./helper"));

    // Non-neutral +++ toml frontmatter override is refused fail-closed without creating output.
    let fm_src = dir.path().join("frontmatter.fab");
    let fm_out = dir.path().join("frontmatter_out.fab");
    fs::write(&fm_src, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n")
        .expect("write frontmatter src");
    let fm_res = run_faber(&[
        "ir",
        "export-dual",
        fm_src.to_str().expect("utf-8"),
        "-o",
        fm_out.to_str().expect("utf-8"),
    ]);
    assert!(!fm_res.status.success());
    assert!(!fm_out.exists());

    // Reject WebAssembly magic payload via --from-ir.
    fs::write(&bad_wasm, b"\0asm\x01\x00\x00\x00").expect("write wasm");
    let wasm_res = run_faber(&[
        "ir",
        "export-dual",
        main_file.to_str().expect("utf-8"),
        "--from-ir",
        bad_wasm.to_str().expect("utf-8"),
        "-o",
        bad_out.to_str().expect("utf-8"),
    ]);
    assert!(!wasm_res.status.success());
    assert!(!bad_out.exists());

    // Reject IR-only candidate missing carried provider ./helper.
    let mut reduced = decoded;
    reduced.provider_units.clear();
    let reduced_sexp = radix_hir_fhir::encode_sexp(&reduced).expect("encode reduced");
    let reduced_digest = radix::module::driver::portable_hir_payload_digest(&reduced_sexp);
    let reduced_doc = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:{reduced_digest}\n{reduced_sexp}"
    );
    fs::write(&stripped_ir, reduced_doc).expect("write stripped ir");
    let missing_res = run_faber(&[
        "ir",
        "export-dual",
        main_file.to_str().expect("utf-8"),
        "--from-ir",
        stripped_ir.to_str().expect("utf-8"),
        "-o",
        stripped_out.to_str().expect("utf-8"),
    ]);
    assert!(!missing_res.status.success());
    assert!(!stripped_out.exists());
}

#[test]
fn ir_export_dual_signed_input_refused_by_default_and_unsigned_copy_opt_in() {
    let dir = tempfile::tempdir().expect("tempdir");
    let signed = dir.path().join("signed.fab");
    let refused_out = dir.path().join("refused.fab");
    let copy_out = dir.path().join("unsigned_copy.fab");
    let rev = dir.path().join("rev.json");
    let restored = dir.path().join("restored_signed.fab");

    let unsigned = "+++ faber\nmain {\n    assert 1 ≡ 1\n}\n";
    let signed_text = make_signed_doc(unsigned, "\n");
    fs::write(&signed, &signed_text).expect("write signed");
    let signed_sha_before = handroll::sha256_hex(signed_text.as_bytes());

    // Default SignedInputPolicy::Refuse rejects signed input.
    let refused = run_faber(&[
        "ir",
        "export-dual",
        signed.to_str().expect("utf-8"),
        "-o",
        refused_out.to_str().expect("utf-8"),
    ]);
    assert!(!refused.status.success());
    assert!(!refused_out.exists());
    assert_eq!(
        handroll::sha256_hex(&fs::read(&signed).expect("read signed")),
        signed_sha_before
    );

    // Explicit --allow-unsigned-copy emits unsigned separate copy without signature carryover.
    let allowed = run_faber(&[
        "ir",
        "export-dual",
        signed.to_str().expect("utf-8"),
        "-o",
        copy_out.to_str().expect("utf-8"),
        "--reversal",
        rev.to_str().expect("utf-8"),
        "--allow-unsigned-copy",
    ]);
    assert!(
        allowed.status.success(),
        "unsigned copy failed: {}",
        String::from_utf8_lossy(&allowed.stderr)
    );
    assert_eq!(
        handroll::sha256_hex(&fs::read(&signed).expect("read signed")),
        signed_sha_before
    );

    let copy_text = fs::read_to_string(&copy_out).expect("read unsigned copy");
    assert!(
        inspect_signature_trailer(&copy_text)
            .expect("inspect trailer")
            .is_none(),
        "unsigned out-of-place copy must never carry old signatures onto modified bytes"
    );
    assert!(!copy_text.contains("+++ signature"));

    // Stripping with retained reversal metadata restores exact original signed bytes.
    let strip = run_faber(&[
        "ir",
        "strip-dual",
        copy_out.to_str().expect("utf-8"),
        "-o",
        restored.to_str().expect("utf-8"),
        "--reversal",
        rev.to_str().expect("utf-8"),
    ]);
    assert!(
        strip.status.success(),
        "strip signed copy failed: {}",
        String::from_utf8_lossy(&strip.stderr)
    );
    assert_eq!(
        fs::read_to_string(&restored).expect("read restored signed"),
        signed_text
    );
}

#[test]
fn ir_export_standalone_exports_complete_carriage_deterministically_and_fails_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pkg_root = dir.path().join("pkg");
    let isolated_dir = dir.path().join("isolated");
    fs::create_dir_all(&isolated_dir).expect("mkdir isolated");

    // 1. Clean package without cache store fails closed and does not create target/faber/ir/v1.
    let uncached = dir.path().join("uncached");
    fs::create_dir_all(uncached.join("src")).expect("mkdir uncached");
    fs::write(
        uncached.join("faber.toml"),
        "[package]\nname = \"uncached\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(uncached.join("src/main.fab"), "main {}\n").expect("write main");
    let no_cache_out = isolated_dir.join("no_cache.fab");
    let no_cache_res = run_faber(&[
        "ir",
        "export-standalone",
        uncached.to_str().expect("utf-8"),
        "-o",
        no_cache_out.to_str().expect("utf-8"),
    ]);
    assert!(!no_cache_res.status.success());
    assert!(!no_cache_out.exists());
    assert!(!uncached.join(STORE_V2_RELATIVE_ROOT).exists());

    // 2. Publish validated reduced package cache with nested same-spelling ./util imports.
    publish_reduced_nested_package(&pkg_root, false);
    let store_root = pkg_root.join(STORE_V2_RELATIVE_ROOT);
    let store_before = collect_store_snapshot(&store_root);

    let out_a = isolated_dir.join("standalone_a.fab");
    let out_b = isolated_dir.join("standalone_b.fab");

    let res_a = run_faber(&[
        "ir",
        "export-standalone",
        pkg_root.to_str().expect("utf-8"),
        "-o",
        out_a.to_str().expect("utf-8"),
    ]);
    assert!(
        res_a.status.success(),
        "export-standalone failed: {}",
        String::from_utf8_lossy(&res_a.stderr)
    );
    let res_b = run_faber(&[
        "ir",
        "export-standalone",
        pkg_root.to_str().expect("utf-8"),
        "-o",
        out_b.to_str().expect("utf-8"),
    ]);
    assert!(res_b.status.success());

    // Deterministic re-export byte equality.
    let bytes_a = fs::read(&out_a).expect("read out_a");
    let bytes_b = fs::read(&out_b).expect("read out_b");
    assert_eq!(
        bytes_a, bytes_b,
        "standalone re-export must be byte-identical"
    );

    // Store untouched before/after export.
    assert_eq!(collect_store_snapshot(&store_root), store_before);

    // Strict standalone decode + validate_hir_artifact + load_portable_hir_document.
    let text = String::from_utf8(bytes_a).expect("UTF-8 standalone doc");
    let split = split_frontmatter(&text).expect("split standalone");
    assert!(split.hir_section().and_then(|s| s.digest).is_some());
    assert!(!text.contains("+++ faber"));
    let artifact = radix_hir_fhir::decode_sexp(split.hir_section().expect("hir").content)
        .expect("decode standalone");
    radix_hir_fhir::validate_hir_artifact(&artifact).expect("strict standalone validation");
    load_portable_hir_document(
        &Config::default().with_target(Target::HirFhir),
        "standalone_a.fab",
        &text,
    )
    .expect("strict portable HIR reload");

    // Verify unsupported tiers and routes are explicitly refused without creating output.
    for bad_tier in ["iface", "air", "mir", "kir", "lir"] {
        let bad_out = isolated_dir.join(format!("bad_tier_{bad_tier}.fab"));
        let res = run_faber(&[
            "ir",
            "export-standalone",
            pkg_root.to_str().expect("utf-8"),
            "-o",
            bad_out.to_str().expect("utf-8"),
            "--tier",
            bad_tier,
        ]);
        assert!(
            !res.status.success(),
            "expected refusal for tier {bad_tier}"
        );
        assert!(!bad_out.exists());
    }
    for bad_route in [
        "reduced-package-rename",
        "package-cache-mir",
        "package-cache-air",
        "package-cache-lir",
        "package-cache-kir",
        "package-cache-iface",
    ] {
        let bad_out = isolated_dir.join(format!("bad_route_{bad_route}.fab"));
        let res = run_faber(&[
            "ir",
            "export-standalone",
            pkg_root.to_str().expect("utf-8"),
            "-o",
            bad_out.to_str().expect("utf-8"),
            "--route",
            bad_route,
        ]);
        assert!(
            !res.status.success(),
            "expected refusal for route {bad_route}"
        );
        assert!(!bad_out.exists());
    }

    // Refuse overwriting signed destination or aliasing package inputs.
    let signed_dest = isolated_dir.join("signed_standalone.fab");
    let signed_text = make_signed_doc("main {}\n", "\n");
    fs::write(&signed_dest, &signed_text).expect("write signed dest");
    let res_signed = run_faber(&[
        "ir",
        "export-standalone",
        pkg_root.to_str().expect("utf-8"),
        "-o",
        signed_dest.to_str().expect("utf-8"),
    ]);
    assert!(!res_signed.status.success());
    assert_eq!(
        fs::read_to_string(&signed_dest).expect("signed untouched"),
        signed_text
    );

    let sym_to_entry = isolated_dir.join("sym_entry.fab");
    symlink(pkg_root.join("src/main.fab"), &sym_to_entry).expect("symlink entry");
    let res_sym = run_faber(&[
        "ir",
        "export-standalone",
        pkg_root.to_str().expect("utf-8"),
        "-o",
        sym_to_entry.to_str().expect("utf-8"),
    ]);
    assert!(!res_sym.status.success());

    // Refuse smuggled local provider inside reduced package cache.
    let smuggled_pkg = dir.path().join("smuggled_pkg");
    publish_reduced_nested_package(&smuggled_pkg, true);
    let smuggled_out = isolated_dir.join("smuggled_out.fab");
    let res_smuggled = run_faber(&[
        "ir",
        "export-standalone",
        smuggled_pkg.to_str().expect("utf-8"),
        "-o",
        smuggled_out.to_str().expect("utf-8"),
    ]);
    assert!(!res_smuggled.status.success());
    assert!(!smuggled_out.exists());
}
