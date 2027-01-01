//! Unit tests for pipeline-keyed HIR pass output reuse (`#4864`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use faber_cli::emitter_protocol::{
    Capabilities, HostHirIdentity, PassCapabilities, PassProviderIdentity, Tier, WireFamily,
};
use radix::program::ir_cache::{PackageRouteKind, Sha256Hex};

use super::ir_cache_output::{
    EMITTED_OUTPUT_SCHEMA_VERSION, EmittedOutputKey, OutputTargetOptions, compute_output_key_digest,
};
use super::pass_cache::{
    PassCacheLookupOutcome, PassPipelineFingerprintSpec, PassPipelineOptionsSpec,
    PassStageFingerprintSpec, TerminalTargetFingerprintSpec, compute_external_executable_sha256,
    compute_in_process_pass_digest, compute_pass_pipeline_fingerprint, is_plan_cache_eligible,
    try_hit_pass_output_cache,
};
use super::pass_plan::{
    PassPlanOptions, PlannedTerminalTarget, ProbeLimits, plan_hir_pass_chain_with,
};

fn base_output_options(pass_fp: Option<Sha256Hex>) -> OutputTargetOptions {
    OutputTargetOptions {
        target: "mockhir".to_owned(),
        route: PackageRouteKind::Emit,
        verb: "emit".to_owned(),
        files_bundle: false,
        runnable: false,
        output_extension: "txt".to_owned(),
        emit_library: false,
        browser_glue: false,
        entry_file_name: None,
        experimental_bfab: false,
        with_tests: false,
        pass_pipeline_fingerprint: pass_fp,
    }
}

fn legacy_zero_pass_digest(
    schema_version: u32,
    exact_key_digest: &Sha256Hex,
    emitter_sha256: &Sha256Hex,
    options: &OutputTargetOptions,
) -> Sha256Hex {
    fn hash_str(hasher: &mut handroll::Sha256, value: &str) {
        hasher.update(&(value.len() as u64).to_be_bytes());
        hasher.update(value.as_bytes());
    }

    let mut hasher = handroll::Sha256::new();
    hasher.update(b"faber.ir-cache.emitted-output-key.v1\0");
    hasher.update(&schema_version.to_be_bytes());
    hash_str(&mut hasher, exact_key_digest.as_str());
    hash_str(&mut hasher, emitter_sha256.as_str());
    hash_str(&mut hasher, &options.target);
    hash_str(&mut hasher, options.route.as_str());
    hash_str(&mut hasher, &options.verb);
    hasher.update(&[
        u8::from(options.files_bundle),
        u8::from(options.runnable),
        u8::from(options.emit_library),
        u8::from(options.browser_glue),
        u8::from(options.experimental_bfab),
        u8::from(options.with_tests),
    ]);
    hash_str(&mut hasher, &options.output_extension);
    match &options.entry_file_name {
        Some(name) => {
            hasher.update(&[1]);
            hash_str(&mut hasher, name);
        }
        None => hasher.update(&[0]),
    }
    Sha256Hex::parse("test.legacy_digest", hasher.finalize_hex()).unwrap()
}

fn sample_stage(index: usize, name: &str, provider_tag: &[u8]) -> PassStageFingerprintSpec {
    PassStageFingerprintSpec {
        stage_index: index,
        requested_name: name.to_owned(),
        canonical_name: name.to_owned(),
        in_process: false,
        provider_sha256: Sha256Hex::of_bytes(provider_tag),
        protocol_version: 1,
        supports_package: false,
        deterministic: true,
        cacheable: true,
        input_tier: Tier::Hir,
        input_schema_version: 169,
        input_shape_hash: 12345,
        output_tier: Tier::Hir,
        output_schema_version: 169,
        output_shape_hash: 12345,
    }
}

fn sample_external_terminal(target: &str) -> TerminalTargetFingerprintSpec {
    TerminalTargetFingerprintSpec::ExternalEmitter {
        canonical_target: target.to_owned(),
        in_process: false,
        emitter_sha256: Sha256Hex::of_bytes(format!("emitter:{target}").as_bytes()),
        protocol_version: 1,
        negotiated_tier: Tier::Hir,
        negotiated_family: WireFamily::Legacy,
        negotiated_version: 169,
        supports_package: false,
        supports_emit_library: true,
        host_float_widen: false,
        supports_rational: false,
        package_omit_local_providers: false,
        package_compact_hir: false,
        output_extension: "txt".to_owned(),
        library_output_extension: None,
    }
}

fn sample_pipeline_spec(stages: Vec<PassStageFingerprintSpec>) -> PassPipelineFingerprintSpec {
    PassPipelineFingerprintSpec {
        host: HostHirIdentity {
            protocol_version: 1,
            schema_version: 169,
            shape_hash: 12345,
        },
        stages,
        terminal: sample_external_terminal("mockhir"),
        options: PassPipelineOptionsSpec {
            package_mode: false,
            emit_library: false,
            host_float_widen: false,
            edition: Some("balbus".to_owned()),
        },
        dependency_digests: BTreeMap::from([(
            "import::src/main.fab::./helper".to_owned(),
            Sha256Hex::of_bytes(b"helper-v1"),
        )]),
    }
}

#[test]
fn pass_cache_zero_pass_key_is_byte_identical_and_backwards_compatible() {
    let exact = Sha256Hex::of_bytes(b"exact-pkg");
    let emitter = Sha256Hex::of_bytes(b"emitter-bin");
    let options = base_output_options(None);

    let key = EmittedOutputKey::compute(exact.clone(), emitter.clone(), options.clone()).unwrap();
    let expected =
        legacy_zero_pass_digest(EMITTED_OUTPUT_SCHEMA_VERSION, &exact, &emitter, &options);
    assert_eq!(key.digest, expected);
    assert_eq!(
        compute_output_key_digest(EMITTED_OUTPUT_SCHEMA_VERSION, &exact, &emitter, &options)
            .unwrap(),
        expected
    );

    // Empty pass stage list yields `None` so zero-pass key compatibility holds end-to-end.
    let empty_spec = sample_pipeline_spec(Vec::new());
    assert_eq!(
        compute_pass_pipeline_fingerprint(&empty_spec).unwrap(),
        None
    );

    // Serializing `OutputTargetOptions` without passes omits `pass_pipeline_fingerprint`
    // and deserializes legacy JSON lacking the field back to the exact same digest.
    let serialized = serde_json::to_value(&options).unwrap();
    assert!(
        serialized.get("pass_pipeline_fingerprint").is_none(),
        "zero-pass JSON must omit pass_pipeline_fingerprint"
    );
    let legacy_json = serde_json::json!({
        "target": "mockhir",
        "route": "emit",
        "verb": "emit",
        "files_bundle": false,
        "runnable": false,
        "output_extension": "txt",
        "emit_library": false,
        "browser_glue": false,
        "experimental_bfab": false,
        "with_tests": false
    });
    let deserialized: OutputTargetOptions = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(deserialized, options);
}

#[test]
fn pass_cache_pipeline_fingerprint_distinguishes_all_dimensions() {
    let exact = Sha256Hex::of_bytes(b"exact-pkg");
    let emitter = Sha256Hex::of_bytes(b"emitter-bin");

    let stage_a = sample_stage(0, "add1", b"pass-add1-v1");
    let stage_b = sample_stage(1, "double", b"pass-double-v1");

    let base_spec = sample_pipeline_spec(vec![stage_a.clone(), stage_b.clone()]);
    let base_fp = compute_pass_pipeline_fingerprint(&base_spec)
        .unwrap()
        .expect("non-empty pipeline yields fingerprint");
    assert_eq!(
        compute_pass_pipeline_fingerprint(&base_spec)
            .unwrap()
            .as_ref(),
        Some(&base_fp)
    );

    // 0. No-pass vs identity-pass key isolation.
    let zero_key =
        EmittedOutputKey::compute(exact.clone(), emitter.clone(), base_output_options(None))
            .unwrap();
    let identity_fp = compute_pass_pipeline_fingerprint(&sample_pipeline_spec(vec![sample_stage(
        0,
        "identity",
        b"pass-identity",
    )]))
    .unwrap()
    .unwrap();
    let identity_key = EmittedOutputKey::compute(
        exact.clone(),
        emitter.clone(),
        base_output_options(Some(identity_fp)),
    )
    .unwrap();
    assert_ne!(zero_key.digest, identity_key.digest);

    // 1. Order flip: [a, b] vs [b, a].
    let flipped_spec = sample_pipeline_spec(vec![
        sample_stage(0, "double", b"pass-double-v1"),
        sample_stage(1, "add1", b"pass-add1-v1"),
    ]);
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&flipped_spec)
            .unwrap()
            .unwrap()
    );

    // 2. Multiplicity: [a] vs [a, a].
    let single_spec = sample_pipeline_spec(vec![sample_stage(0, "add1", b"pass-add1-v1")]);
    let repeat_spec = sample_pipeline_spec(vec![
        sample_stage(0, "add1", b"pass-add1-v1"),
        sample_stage(1, "add1", b"pass-add1-v1"),
    ]);
    assert_ne!(
        compute_pass_pipeline_fingerprint(&single_spec)
            .unwrap()
            .unwrap(),
        compute_pass_pipeline_fingerprint(&repeat_spec)
            .unwrap()
            .unwrap()
    );

    // 3. Length-delimited boundary: ["ab", "c"] vs ["a", "bc"].
    let boundary_1 = sample_pipeline_spec(vec![
        sample_stage(0, "ab", b"p1"),
        sample_stage(1, "c", b"p2"),
    ]);
    let boundary_2 = sample_pipeline_spec(vec![
        sample_stage(0, "a", b"p1"),
        sample_stage(1, "bc", b"p2"),
    ]);
    assert_ne!(
        compute_pass_pipeline_fingerprint(&boundary_1)
            .unwrap()
            .unwrap(),
        compute_pass_pipeline_fingerprint(&boundary_2)
            .unwrap()
            .unwrap()
    );

    // 4. Changed provider bytes at a stable path on disk.
    let temp = tempfile::tempdir().unwrap();
    let exe_path = temp.path().join("faber-pass-add1");
    std::fs::write(&exe_path, b"#!/bin/sh\necho v1\n").unwrap();
    let sha_v1 = compute_external_executable_sha256(&exe_path, "test.v1").unwrap();
    std::fs::write(&exe_path, b"#!/bin/sh\necho v2\n").unwrap();
    let sha_v2 = compute_external_executable_sha256(&exe_path, "test.v2").unwrap();
    assert_ne!(sha_v1, sha_v2);

    let mut replaced_bytes_spec = base_spec.clone();
    replaced_bytes_spec.stages[0].provider_sha256 = sha_v2;
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&replaced_bytes_spec)
            .unwrap()
            .unwrap()
    );

    // Linked in-process provider identity differs from external and between pass names.
    let current_exe_sha = Sha256Hex::of_bytes(b"compiler-exe");
    let linked_a = compute_in_process_pass_digest(
        &PassProviderIdentity::in_process("add1", "in-process://faber-pass-add1"),
        &current_exe_sha,
    )
    .unwrap();
    let linked_b = compute_in_process_pass_digest(
        &PassProviderIdentity::in_process("double", "in-process://faber-pass-double"),
        &current_exe_sha,
    )
    .unwrap();
    assert_ne!(linked_a, linked_b);

    // 5. Changed options (--library, host_float_widen, supports_package, edition).
    let mut lib_spec = base_spec.clone();
    lib_spec.options.emit_library = true;
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&lib_spec)
            .unwrap()
            .unwrap()
    );

    let mut widen_spec = base_spec.clone();
    widen_spec.options.host_float_widen = true;
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&widen_spec)
            .unwrap()
            .unwrap()
    );

    let mut pkg_opt_spec = base_spec.clone();
    pkg_opt_spec.stages[0].supports_package = true;
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&pkg_opt_spec)
            .unwrap()
            .unwrap()
    );

    let mut edition_spec = base_spec.clone();
    edition_spec.options.edition = Some("hyginus".to_owned());
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&edition_spec)
            .unwrap()
            .unwrap()
    );

    // 6. Changed dependency content.
    let mut dep_spec = base_spec.clone();
    dep_spec.dependency_digests.insert(
        "import::src/main.fab::./helper".to_owned(),
        Sha256Hex::of_bytes(b"helper-v2"),
    );
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&dep_spec)
            .unwrap()
            .unwrap()
    );

    // 7. Changed HIR wire identity (schema_version or shape_hash on input/output/host).
    let mut schema_spec = base_spec.clone();
    schema_spec.stages[0].output_schema_version = 170;
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&schema_spec)
            .unwrap()
            .unwrap()
    );

    let mut shape_spec = base_spec.clone();
    shape_spec.stages[0].input_shape_hash = 99999;
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&shape_spec)
            .unwrap()
            .unwrap()
    );

    // 8. Changed protocol_version.
    let mut proto_spec = base_spec.clone();
    proto_spec.stages[0].protocol_version = 2;
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&proto_spec)
            .unwrap()
            .unwrap()
    );

    // 9. Changed terminal target (external vs external, external vs builtin hir, wire family).
    let mut target2_spec = base_spec.clone();
    target2_spec.terminal = sample_external_terminal("mockhir2");
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&target2_spec)
            .unwrap()
            .unwrap()
    );

    let mut builtin_spec = base_spec.clone();
    builtin_spec.terminal = TerminalTargetFingerprintSpec::BuiltinHir {
        compiler_sha256: Sha256Hex::of_bytes(b"compiler-exe"),
        protocol_version: 1,
        schema_version: 169,
        shape_hash: 12345,
    };
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&builtin_spec)
            .unwrap()
            .unwrap()
    );

    let mut canonical_term_spec = base_spec.clone();
    if let TerminalTargetFingerprintSpec::ExternalEmitter {
        negotiated_family,
        negotiated_version,
        ..
    } = &mut canonical_term_spec.terminal
    {
        *negotiated_family = WireFamily::Canonical;
        *negotiated_version = 1;
    }
    assert_ne!(
        base_fp,
        compute_pass_pipeline_fingerprint(&canonical_term_spec)
            .unwrap()
            .unwrap()
    );
}

#[cfg(unix)]
fn write_pass_plugin(dir: &PathBuf, name: &str, deterministic: bool, cacheable: bool) {
    use std::os::unix::fs::PermissionsExt;
    let host = HostHirIdentity::current();
    let caps = format!(
        r#"{{"protocol_version":{},"role":"pass","name":"{name}","description":"unit pass","supports_package":false,"deterministic":{deterministic},"cacheable":{cacheable},"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        host.protocol_version,
        host.schema_version,
        host.shape_hash_decimal(),
        host.schema_version,
        host.shape_hash_decimal(),
    );
    let path = dir.join(format!("faber-pass-{name}"));
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then\n  printf '%s\\n' '{caps}'\n  exit 0\nfi\ncat\n"
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(unix)]
#[test]
fn pass_cache_bypasses_uncacheable_nondeterministic_and_no_ir_cache() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins");
    let work_dir = temp.path().join("work");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&work_dir).unwrap();

    let src_file = work_dir.join("sample.fab");
    std::fs::write(&src_file, "main {}\n").unwrap();

    write_pass_plugin(&plugin_dir, "cache_ok", true, true);
    write_pass_plugin(&plugin_dir, "nondet", false, true);
    write_pass_plugin(&plugin_dir, "uncacheable", true, false);

    let plan_options = PassPlanOptions {
        host: HostHirIdentity::current(),
        probe_limits: ProbeLimits::default(),
        pass_search_dirs: Some(vec![plugin_dir.clone()]),
        resolve_linked_with_search_dirs: false,
        emitter_search_dirs: Some(vec![plugin_dir]),
    };

    let ok_plan = plan_hir_pass_chain_with(&["cache_ok"], "hir", false, &plan_options).unwrap();
    assert!(is_plan_cache_eligible(&ok_plan));

    let nondet_plan =
        plan_hir_pass_chain_with(&["cache_ok", "nondet"], "hir", false, &plan_options).unwrap();
    assert!(!is_plan_cache_eligible(&nondet_plan));

    let uncacheable_plan =
        plan_hir_pass_chain_with(&["uncacheable"], "hir", false, &plan_options).unwrap();
    assert!(!is_plan_cache_eligible(&uncacheable_plan));

    let mut args = crate::cli::EmitArgs {
        kernel: crate::cli::KernelPolicyArgs::default(),
        diagnostics: crate::cli::DiagnosticsArgs::default(),
        source: crate::cli::SourcePolicyArgs::default(),
        target: "hir".to_owned(),
        asm: false,
        kir_target: None,
        emit_library: false,
        with_tests: false,
        experimental_bfab: false,
        internal_standalone_air: false,
        internal_mir_arena: false,
        internal_hir_host_float_widen: false,
        internal_hir_canonical: false,
        hir_format: None,
        internal_lir_canonical: false,
        cache: false,
        routing: crate::cli::PackageRoutingArgs::default(),
        format: false,
        linter: false,
        no_ir_cache: false,
        reflection: false,
        threads: None,
        output: None,
        out_dir: None,
        passes: vec!["cache_ok".to_owned()],
        input: vec![src_file.display().to_string()],
        library: crate::cli::LibraryHomeArgs::default(),
    };

    // 1. Nondeterministic stage -> bypasses read & write (`publish_plan` is `None`).
    let nondet_outcome = try_hit_pass_output_cache(
        &args,
        &nondet_plan,
        &PlannedTerminalTarget::BuiltinHir,
        false,
        false,
    )
    .unwrap();
    assert!(matches!(
        nondet_outcome,
        PassCacheLookupOutcome::Miss { publish_plan: None }
    ));

    // 2. Uncacheable stage -> bypasses read & write (`publish_plan` is `None`).
    let uncache_outcome = try_hit_pass_output_cache(
        &args,
        &uncacheable_plan,
        &PlannedTerminalTarget::BuiltinHir,
        false,
        false,
    )
    .unwrap();
    assert!(matches!(
        uncache_outcome,
        PassCacheLookupOutcome::Miss { publish_plan: None }
    ));

    // 3. `--no-ir-cache` -> bypasses even when passes are cache-eligible.
    args.no_ir_cache = true;
    let no_cache_outcome = try_hit_pass_output_cache(
        &args,
        &ok_plan,
        &PlannedTerminalTarget::BuiltinHir,
        false,
        false,
    )
    .unwrap();
    assert!(matches!(
        no_cache_outcome,
        PassCacheLookupOutcome::Miss { publish_plan: None }
    ));

    // 4. Stdin (`-`) -> bypasses even when cache is enabled and passes are cache-eligible.
    args.no_ir_cache = false;
    args.input = vec!["-".to_owned()];
    let stdin_outcome = try_hit_pass_output_cache(
        &args,
        &ok_plan,
        &PlannedTerminalTarget::BuiltinHir,
        false,
        false,
    )
    .unwrap();
    assert!(matches!(
        stdin_outcome,
        PassCacheLookupOutcome::Miss { publish_plan: None }
    ));

    // 5. Normal eligible file -> cold miss with `publish_plan: Some(...)`!
    args.input = vec![src_file.display().to_string()];
    let eligible_outcome = try_hit_pass_output_cache(
        &args,
        &ok_plan,
        &PlannedTerminalTarget::BuiltinHir,
        false,
        false,
    )
    .unwrap();
    assert!(matches!(
        eligible_outcome,
        PassCacheLookupOutcome::Miss {
            publish_plan: Some(_)
        }
    ));
    assert!(
        !work_dir.join("target").exists(),
        "cold miss lookup must not create cache directories"
    );

    // Unused helper check to ensure `Capabilities` import is exercised cleanly.
    let _caps_check: Option<Capabilities> = None;
    let _pass_caps_check: Option<PassCapabilities> = None;
}
