#![cfg(feature = "private-tests")]
//! Discovery, capabilities, bundling, refusal, and mock-plugin dispatch checks for external emitters.

use super::*;
use std::sync::Mutex;

fn schema_fixture(text: &str) -> String {
    text.replace("HIR_SCHEMA_FIXTURE", &HIR_SCHEMA.to_string())
        .replace("AIR_SCHEMA_FIXTURE", &AIR_SCHEMA.to_string())
        .replace(
            "PACKAGE_MIR_SCHEMA_FIXTURE",
            &PACKAGE_MIR_SCHEMA.to_string(),
        )
        .replace("MIR_SCHEMA_FIXTURE", &MIR_SCHEMA.to_string())
        .replace("LIR_SCHEMA_FIXTURE", &LIR_SCHEMA.to_string())
        .replace("KIR_SCHEMA_FIXTURE", &KIR_SCHEMA.to_string())
}

/// Serializes every test that mutates `PATH`, which is process-global state.
static ENV_LOCK: Mutex<()> = Mutex::new(());

#[cfg(unix)]
fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, body).expect("write mock plugin");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("mark mock plugin executable");
    path
}

/// A mock plugin shell script answering `capabilities` from `$MOCK_CAPS` and, on `emit`,
/// copying its stdin document to `$MOCK_RECEIVED` and printing its stdout artifact.
#[cfg(unix)]
fn mock_plugin_script() -> String {
    "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat \"$MOCK_CAPS\"\n    ;;\n  emit)\n    cat > \"$MOCK_RECEIVED\"\n    if [ -n \"$MOCK_REFUSE\" ]; then\n      printf '%s\\n' \"$MOCK_REFUSE\" >&2\n      exit 1\n    fi\n    printf 'emit ok\\n'\n    ;;\n  *)\n    echo \"unknown argument: $1\" >&2\n    exit 2\n    ;;\nesac\n"
        .to_owned()
}

/// Install a mock `faber-emit-<name>` whose `capabilities` answers with `descriptor`.
#[cfg(unix)]
fn install_mock_plugin(dir: &Path, name: &str, descriptor: &str) {
    std::fs::write(dir.join("caps.json"), descriptor).expect("write mock descriptor");
    write_executable(dir, &format!("faber-emit-{name}"), &mock_plugin_script());
}

/// Drive [`emit_with`] against a mock plugin and return the document the plugin received.
#[cfg(unix)]
fn run_mock_emit(
    dir: &Path,
    name: &str,
    descriptor: &str,
    prepare: &PrepareTier<'_>,
    refuse: Option<&str>,
) -> Result<String, Failure> {
    install_mock_plugin(dir, name, descriptor);
    let received = dir.join("received.fab");
    let output = dir.join("out.txt");
    let result = with_mock_env(dir, &received, refuse, |stdin| {
        emit_with(name, "input.fab", stdin, Some(&output), prepare)
            .map(|()| std::fs::read_to_string(&received).expect("plugin received document"))
    });
    // The plugin's stdout artifact lands in the requested output file.
    if result.is_ok() {
        let artifact = std::fs::read_to_string(&output).expect("plugin output file");
        assert!(
            artifact.contains("emit ok"),
            "unexpected plugin output: {artifact}"
        );
    }
    result
}

/// Point `PATH` and the mock-script variables at `dir` for one emit and run `body`.
#[cfg(unix)]
fn with_mock_env<R>(
    dir: &Path,
    received: &Path,
    refuse: Option<&str>,
    body: impl FnOnce(Option<&[u8]>) -> R,
) -> R {
    let guard = ENV_LOCK.lock().unwrap();
    let previous = std::env::var_os("PATH");
    let previous_home = std::env::var_os("HOME");
    // Isolate discovery but keep the mock scripts' POSIX utilities available.
    let dirs = [dir, Path::new("/usr/bin"), Path::new("/bin")];
    unsafe { std::env::set_var("HOME", dir) };
    unsafe { std::env::set_var("PATH", std::env::join_paths(dirs).unwrap()) };
    unsafe { std::env::set_var("MOCK_CAPS", dir.join("caps.json")) };
    unsafe { std::env::set_var("MOCK_RECEIVED", received) };
    match refuse {
        Some(text) => unsafe { std::env::set_var("MOCK_REFUSE", text) },
        None => unsafe { std::env::remove_var("MOCK_REFUSE") },
    }
    let result = body(None);
    match previous {
        Some(value) => unsafe { std::env::set_var("PATH", value) },
        None => unsafe { std::env::remove_var("PATH") },
    }
    match previous_home {
        Some(value) => unsafe { std::env::set_var("HOME", value) },
        None => unsafe { std::env::remove_var("HOME") },
    }
    unsafe { std::env::remove_var("MOCK_CAPS") };
    unsafe { std::env::remove_var("MOCK_RECEIVED") };
    unsafe { std::env::remove_var("MOCK_REFUSE") };
    drop(guard);
    result
}

fn caps_json(name: &str, tiers: &str, extra: &str) -> String {
    format!(
        r#"{{"protocol_version":1,"target":"{name}","description":"mock emitter","output_extension":"x","supports_build":true,"input_tiers":[{tiers}]{extra}}}"#
    )
}

const VALID_AIR: &str = "(air (schema 1) (types) (origins) (functions) (companions))";

/// Canned `+++ sexp` documents for the tier a mock plugin requests.
fn canned_prepare(tier: Tier, _request: &TierInput<'_>) -> Result<String, Failure> {
    let source = "+++\nlocale = \"en\"\n+++\n\nfn example() → i32 { return 1 }\n";
    #[cfg(feature = "hir-fhir")]
    if tier == Tier::Hir {
        let session = radix::module::driver::Session::new(
            radix::module::driver::Config::default().with_dev_locale_root(),
        );
        let analysis = radix::module::driver::analyze_source(
            &session,
            "fixture.fab",
            source,
            Default::default(),
        )
        .unwrap();
        return Ok(radix::services::encode_portable_hir_package_document(
            "fixture.fab",
            &analysis,
            &radix::module::driver::Config::default().with_dev_locale_root(),
            false,
        )
        .unwrap());
    }
    #[cfg(feature = "run")]
    if tier == Tier::Mir {
        return Ok(radix::services::mir_output_for_source_with_arena(
            "fixture.fab",
            source,
            radix::module::driver::Config::default().with_dev_locale_root(),
            _request.mir_arena,
        )
        .unwrap());
    }
    if tier == Tier::Air {
        return Ok(format!(
            "+++ toml\n[package]\nname = \"x\"\n\n+++ sexp air\n{VALID_AIR}\n"
        ));
    }
    Ok(format!(
        "+++ toml\n[package]\nname = \"x\"\n\n+++ sexp {}\n({} body)\n",
        tier.spelling(),
        tier.spelling()
    ))
}

#[test]
fn capabilities_launch_failure_is_unavailable() {
    let dir = tempfile::tempdir().unwrap();
    let error = capabilities(&dir.path().join("missing-emitter"), "missing").unwrap_err();
    assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(error.contains("cannot run"));
}

#[cfg(unix)]
#[test]
fn disappearing_plugin_is_unavailable_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = caps_json(
        "vanishes",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    std::fs::write(dir.path().join("caps.json"), descriptor).unwrap();
    write_executable(
        dir.path(),
        "faber-emit-vanishes",
        "#!/bin/sh\ncat \"$MOCK_CAPS\"\nrm -f \"$0\"\n",
    );
    let destination = dir.path().join("artifact");
    std::fs::write(&destination, "previous").unwrap();
    let error = with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with(
            "vanishes",
            "input.fab",
            None,
            Some(&destination),
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
    assert_eq!(std::fs::read_to_string(destination).unwrap(), "previous");
}

#[test]
fn protocol_major_and_tier_schema_are_fail_closed() {
    let mut caps = Capabilities {
        protocol_version: 2,
        target: "unity".to_owned(),
        description: String::new(),
        output_extension: String::new(),
        supports_rational: false,
        supports_package: false,
        supports_build: true,
        distinct_build_verb: false,
        package_files_v1: false,
        package_omit_local_providers: false,
        package_compact_hir: false,
        package_bfab_versions: Vec::new(),
        package_module_digests: false,
        library_output_extension: None,
        supports_emit_library: false,
        supports_run: false,
        input_tiers: vec![TierRequest::legacy(Tier::Hir, HIR_SCHEMA)],
        host_float_widen: false,
        standalone_air: false,
        mir_options: None,
        kir_target: None,
        cache_section: None,
        test_emission: None,
    };
    assert!(caps.validate().is_err());
    caps.protocol_version = PROTOCOL_MAJOR;
    caps.input_tiers.clear();
    assert!(caps.validate().is_err());
    caps.input_tiers = vec![TierRequest::legacy(Tier::Mir, 9)];
    assert!(caps.validate().is_err());
    caps.input_tiers = vec![TierRequest::legacy(Tier::Air, 99)];
    let error = caps.validate().unwrap_err();
    assert!(
        error.contains("air") && error.contains("schema version"),
        "{error}"
    );
    caps.input_tiers = vec![TierRequest::legacy(Tier::Lir, 99)];
    let error = caps.validate().unwrap_err();
    assert!(
        error.contains("lir")
            && error.contains("schema version")
            && error.contains(&format!("this faber emits {LIR_SCHEMA}")),
        "{error}"
    );
}

#[test]
fn lir_tier_spelling_schema_and_document_target() {
    assert_eq!(Tier::parse("lir"), Some(Tier::Lir));
    assert_eq!(Tier::Lir.spelling(), "lir");
    assert_eq!(Tier::Lir.document_target(), "lir");
    assert_eq!(Tier::Lir.expected_schema(false), LIR_SCHEMA);
    assert_eq!(Tier::Lir.expected_schema(true), LIR_SCHEMA);
    assert_eq!(Tier::Lir.preparation_available(), cfg!(feature = "lir"));
    #[cfg(feature = "lir")]
    assert_eq!(
        LIR_SCHEMA as u64,
        radix_lir::sexp::SCHEMA_VERSION,
        "LIR_SCHEMA must track the live sexp schema"
    );
    // Word form with explicit schema_versions is accepted; missing schema_version is refused.
    let explicit: Capabilities = serde_json::from_str(&schema_fixture(
        r#"{"protocol_version":1,"target":"cpu","input_tiers":["lir"],"schema_versions":{"lir":LIR_SCHEMA_FIXTURE}}"#,
    ))
    .expect("explicit lir descriptor");
    assert_eq!(
        explicit.input_tiers,
        vec![TierRequest::legacy(Tier::Lir, LIR_SCHEMA)]
    );
    explicit.validate().expect("valid lir descriptor");
    let missing = serde_json::from_str::<Capabilities>(
        r#"{"protocol_version":1,"target":"cpu","input_tiers":["lir"]}"#,
    )
    .expect_err("lir without schema_version must be refused");
    assert!(missing.to_string().contains("schema_version"), "{missing}");
    let mismatched: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"cpu","input_tiers":["lir"],"schema_versions":{"lir":99}}"#,
    )
    .expect("parse mismatched lir descriptor");
    let error = mismatched.validate().unwrap_err();
    assert!(
        error.contains("lir") && error.contains(&format!("this faber emits {LIR_SCHEMA}")),
        "{error}"
    );
}

#[test]
fn air_tier_spelling_schema_and_document_target() {
    assert_eq!(Tier::parse("air"), Some(Tier::Air));
    assert_eq!(Tier::Air.spelling(), "air");
    assert_eq!(Tier::Air.document_target(), "air");
    assert_eq!(Tier::Air.expected_schema(false), AIR_SCHEMA);
    assert_eq!(Tier::Air.expected_schema(true), AIR_SCHEMA);
    assert_eq!(AIR_SCHEMA, 1);
    #[cfg(feature = "device")]
    assert_eq!(
        AIR_SCHEMA as u64,
        radix::module::air::sexp::SCHEMA_VERSION,
        "AIR_SCHEMA must track the live sexp schema"
    );
}

#[test]
fn tier_requests_require_an_explicit_schema_version() {
    // A bare word stays silent about schemas and must be refused, not defaulted.
    let error = serde_json::from_str::<Capabilities>(
        r#"{"protocol_version":1,"target":"web","input_tiers":["hir"]}"#,
    )
    .expect_err("bare tier word must be refused");
    assert!(error.to_string().contains("schema_version"), "{error}");
    // An object without `schema_version` is equally refused.
    let error = serde_json::from_str::<Capabilities>(
        r#"{"protocol_version":1,"target":"web","input_tiers":[{"tier":"kir"}]}"#,
    )
    .expect_err("object without schema_version must be refused");
    assert!(error.to_string().contains("schema_version"), "{error}");
    // An explicit descriptor parses and validates.
    let caps: Capabilities = serde_json::from_str(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}]}"#),
    )
    .expect("parse descriptor");
    assert_eq!(caps.input_tiers[0].tier, Tier::Hir);
    assert_eq!(caps.input_tiers[1].tier, Tier::Kir);
    caps.validate().expect("valid descriptor");
    let mapped: Capabilities = serde_json::from_str(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":["hir",{"tier":"kir"}],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE,"kir":KIR_SCHEMA_FIXTURE}}"#),
    ).expect("explicit schema mapping");
    mapped.validate().expect("valid mapped schemas");
    assert!(serde_json::from_str::<Capabilities>(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":["hir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE,"mir":99}}"#),
    ).unwrap_err().to_string().contains("undeclared input tier `mir`"));
    assert!(serde_json::from_str::<Capabilities>(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":["hir","kir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE}}"#),
    ).is_err());
    assert!(serde_json::from_str::<Capabilities>(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}],"schema_versions":{"hir":2}}"#),
    ).is_err());
    assert!(serde_json::from_str::<Capabilities>(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":["hir"],"schema_versions":{"hir":2,"hir":HIR_SCHEMA_FIXTURE}}"#),
    ).is_err());
    assert!(serde_json::from_str::<Capabilities>(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":[{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}],"mir_options":{"range_guard_i64_edges":"false"}}"#),
    ).is_err());
    assert!(serde_json::from_str::<Capabilities>(
        &schema_fixture(r#"{"protocol_version":1,"target":"web","input_tiers":[{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}],"mir_options":{"range_guard_i64_edges":true,"range_guard_i64_edges":false}}"#),
    ).is_err());
    // The descriptor requests KIR without a profile, which fails closed.
    assert!(caps.check_profiles().is_err());
}

#[test]
fn negotiated_profiles_fail_closed_when_unsupported() {
    let mut caps = Capabilities {
        protocol_version: PROTOCOL_MAJOR,
        target: "unity".to_owned(),
        description: String::new(),
        output_extension: String::new(),
        supports_rational: false,
        supports_package: false,
        supports_build: false,
        distinct_build_verb: false,
        package_files_v1: false,
        package_omit_local_providers: false,
        package_compact_hir: false,
        package_bfab_versions: Vec::new(),
        package_module_digests: false,
        library_output_extension: None,
        supports_emit_library: false,
        supports_run: false,
        input_tiers: vec![TierRequest::legacy(Tier::Hir, HIR_SCHEMA)],
        host_float_widen: true,
        standalone_air: false,
        mir_options: None,
        kir_target: None,
        cache_section: None,
        test_emission: None,
    };
    caps.check_profiles()
        .expect("host float widening is supported");
    caps.host_float_widen = false;
    caps.input_tiers = vec![TierRequest::legacy(Tier::Mir, MIR_SCHEMA)];
    caps.mir_options = None;
    caps.check_profiles()
        .expect("canonical MIR descriptor without mir_options is supported");
    caps.mir_options = Some(MirOptions::Names(vec!["range_guard_i64_edges".to_owned()]));
    caps.check_profiles()
        .expect("default MIR edge guard name is supported");
    caps.mir_options = Some(MirOptions::Names(vec![
        "range_guard_i64_edges".to_owned(),
        "unknown".to_owned(),
    ]));
    assert!(caps.check_profiles().unwrap_err().contains("unknown"));
    caps.mir_options = Some(MirOptions::Settings(
        [("range_guard_i64_edges".to_owned(), false)].into(),
    ));
    let refused = caps
        .check_profiles()
        .expect_err("legacy range_guard_i64_edges: false must fail closed");
    assert!(
        refused.contains("range_guard_i64_edges: false"),
        "{refused}"
    );
    caps.mir_options = Some(MirOptions::Settings(
        [("range_guard_i64_edges".to_owned(), true)].into(),
    ));
    caps.check_profiles()
        .expect("explicit true matches canonical guarded MIR");
    caps.mir_options = Some(MirOptions::Settings([("unknown".to_owned(), false)].into()));
    assert!(caps.check_profiles().unwrap_err().contains("unknown"));
    caps.mir_options = None;
    caps.input_tiers = vec![TierRequest::legacy(Tier::Kir, 1)];
    // A KIR request without a profile is refused: the builtin route requires one.
    assert!(caps.check_profiles().is_err());
    caps.kir_target = Some("cranelift".to_owned());
    caps.check_profiles().expect("kir profile present");
    #[cfg(feature = "kir")]
    {
        caps.kir_target = Some("not-a-builtin-profile".to_owned());
        assert!(
            caps.check_profiles()
                .unwrap_err()
                .contains("not-a-builtin-profile")
        );
    }
}

#[cfg(all(unix, feature = "kir"))]
#[test]
fn unknown_kir_profile_refuses_before_preparation_or_publication() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = caps_json(
        "invalidkir",
        &schema_fixture(r#"{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#),
        r#", "kir_target":"not-a-profile""#,
    );
    let error =
        run_mock_emit(dir.path(), "invalidkir", &descriptor, &canned_prepare, None).unwrap_err();
    assert_eq!(error.status, faber_cli::exit_status::SOFTWARE);
    assert!(error.contains("not-a-profile"));
    assert!(!dir.path().join("received.fab").exists());
    assert!(!dir.path().join("out.txt").exists());
}

#[test]
fn bundle_merges_one_header_and_each_requested_tier() {
    let hir = "+++ toml\n[package]\nname = \"x\"\n\n+++ sexp hir\n(hir)\n";
    let air = format!("+++ toml\n[package]\nname = \"x\"\n\n+++ sexp air\n{VALID_AIR}\n");
    let lir = "+++ sexp lir\n(lir)\n";
    let kir = "+++ toml\n[package]\nname = \"x\"\n\n+++ sexp kir\n(kir)\n";
    let mut tiers = vec![(Tier::Hir, hir.to_owned())];
    if cfg!(feature = "device") {
        tiers.push((Tier::Air, air.to_owned()));
    }
    tiers.extend([(Tier::Lir, lir.to_owned()), (Tier::Kir, kir.to_owned())]);
    let document = bundle(&tiers).expect("bundle");
    assert_eq!(document.matches("+++ toml").count(), 1);
    assert!(document.contains("+++ sexp hir\n(hir)"));
    if cfg!(feature = "device") {
        assert!(document.contains(&format!("+++ sexp air\n{VALID_AIR}")));
    }
    assert!(document.contains("+++ sexp lir\n(lir)"));
    assert!(document.contains("+++ sexp kir\n(kir)"));
}

#[test]
fn bundle_accepts_stamped_hir_section() {
    let hir = "+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:abcd\n(hir)\n";
    let document = bundle(&[(Tier::Hir, hir.to_owned())]).expect("stamped HIR");
    assert!(document.contains("+++ sexp hir\n(hir)"));
}

#[test]
fn plugin_refusals_render_with_category_and_location() {
    let stderr = "{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"message\":\"no shader\",\"file\":\"a.fab\",\"span\":\"3:4\"}\nnote: extra\n";
    let (refusals, other) = parse_refusals(stderr);
    assert_eq!(refusals.len(), 1);
    let rendered = refusals[0].render();
    assert!(
        rendered.contains("E_PLUGIN")
            && rendered.contains("no shader")
            && rendered.contains("a.fab")
            && rendered.contains("3:4"),
        "{rendered}"
    );
    assert_eq!(other, vec!["note: extra".to_owned()]);
}

#[test]
fn refusal_kind_gates_recognition_and_shape_renders() {
    // A JSON record whose kind is not `refusal` passes through verbatim.
    let stderr = "{\"kind\":\"progress\",\"category\":\"E_X\",\"message\":\"stepping\"}\n{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"shape\":\"spanned\",\"message\":\"boom\"}\n";
    let (refusals, other) = parse_refusals(stderr);
    assert_eq!(refusals.len(), 1);
    let rendered = refusals[0].render();
    assert!(
        rendered.contains("E_PLUGIN") && rendered.contains("boom [spanned]"),
        "{rendered}"
    );
    assert_eq!(
        other,
        vec!["{\"kind\":\"progress\",\"category\":\"E_X\",\"message\":\"stepping\"}".to_owned()]
    );
}

#[test]
fn builtin_spellings_are_not_external_targets() {
    assert!(is_builtin_target("clif"));
    assert!(!is_builtin_target("wasm"));
    assert!(!is_builtin_target("wasm-text"));
    assert!(!is_builtin_target("wat"));
    assert!(!is_builtin_target("rust"));
    assert!(!is_builtin_target("unity"));
}

#[cfg(unix)]
#[test]
fn discovery_reads_path_and_lists_plugins() {
    let dir = tempfile::tempdir().expect("tempdir");
    install_mock_plugin(
        dir.path(),
        "webgpu",
        &caps_json(
            "webgpu",
            &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
            "",
        ),
    );
    let dirs = [dir.path().to_path_buf()];
    let found = discover_in("webgpu", &dirs).expect("plugin found in search path");
    assert_eq!(found, dir.path().join("faber-emit-webgpu"));
    let listed = discover_all_in(&dirs);
    assert!(
        listed
            .iter()
            .any(|plugin| plugin.name == "webgpu" && plugin.path == found)
    );
    let err = discover_in("missing", &dirs).expect_err("missing target must fail");
    assert!(
        err.contains("faber library install @faberlang/faber-emit-missing"),
        "missing-target diagnostic should suggest scoped install: {err}"
    );
}

#[cfg(unix)]
#[test]
fn discover_all_finds_active_relative_symlink_and_skips_versioned_siblings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let versioned = dir.path().join("faber-emit-zig-1.0.0");
    write_executable(dir.path(), "faber-emit-zig-1.0.0", "#!/bin/sh\nexit 0\n");
    std::os::unix::fs::symlink("faber-emit-zig-1.0.0", dir.path().join("faber-emit-zig"))
        .expect("relative symlink");
    assert!(versioned.is_file());

    let dirs = [dir.path().to_path_buf()];
    let found = discover_in("zig", &dirs).expect("active symlink resolves");
    assert_eq!(found, dir.path().join("faber-emit-zig"));
    let listed = discover_all_in(&dirs);
    let names: Vec<&str> = listed.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["zig"]);
}

#[cfg(unix)]
#[test]
fn legacy_wgsl_text_spelling_normalizes_to_wgsl_plugin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let descriptor = caps_json(
        "wgsl",
        &schema_fixture(r#"{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#),
        r#","kir_target":"wgsl""#,
    );
    install_mock_plugin(dir.path(), "wgsl", &descriptor);
    let dirs = [dir.path().to_path_buf()];
    let found = discover_in("wgsl-text", &dirs).expect("wgsl-text resolves to faber-emit-wgsl");
    assert_eq!(found, dir.path().join("faber-emit-wgsl"));
    let err = discover_in("wgsl-text", &[]).unwrap_err();
    assert!(
        err.contains("faber-emit-wgsl"),
        "missing-plugin diagnostic should name faber-emit-wgsl: {err}"
    );
    let received = dir.path().join("received.fab");
    let output = dir.path().join("out.wgsl");
    let prepared = with_mock_env(dir.path(), &received, None, |stdin| {
        let caps = capabilities(&found, "wgsl-text").expect("wgsl-text accepts target `wgsl`");
        assert_eq!(caps.target, "wgsl");
        emit_with(
            "wgsl-text",
            "input.fab",
            stdin,
            Some(&output),
            &|tier, request| {
                assert_eq!(tier, Tier::Kir);
                assert_eq!(request.kir_profile, Some("wgsl"));
                Ok("+++ sexp kir\n(program)\n".to_owned())
            },
        )
        .expect("emit_with routes legacy wgsl-text to faber-emit-wgsl");
        std::fs::read_to_string(&received).expect("plugin received document")
    });
    assert!(prepared.contains("+++ sexp kir"));
    assert_eq!(
        std::fs::read_to_string(&output).expect("plugin output"),
        "emit ok\n"
    );
}

#[cfg(unix)]
#[test]
fn discovery_skips_non_executables_and_respects_directory_precedence() {
    let root = tempfile::tempdir().unwrap();
    let home = root.path().join("home");
    let path = root.path().join("path");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&path).unwrap();
    let filename = "faber-emit-precedence";
    std::fs::write(home.join(filename), b"not executable").unwrap();
    let fallback = write_executable(&path, filename, "#!/bin/sh\nexit 0\n");
    let dirs = [home.clone(), path];
    assert_eq!(discover_in("precedence", &dirs).unwrap(), fallback);
    let first = write_executable(&home, filename, "#!/bin/sh\nexit 0\n");
    assert_eq!(discover_in("precedence", &dirs).unwrap(), first);
    let rows = discover_all_in(&dirs);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, "precedence");
    assert_eq!(rows[0].path, first);
}

#[cfg(unix)]
#[test]
fn mock_hir_plugin_receives_one_sexp_hir_section() {
    let dir = tempfile::tempdir().expect("tempdir");
    let descriptor = caps_json(
        "mockhir",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let document = run_mock_emit(dir.path(), "mockhir", &descriptor, &canned_prepare, None)
        .expect("external emit");
    assert!(document.contains("+++ sexp hir"), "{document}");
    assert!(!document.contains("+++ sexp kir"), "{document}");
}

#[cfg(unix)]
#[test]
fn mock_mir_plugin_receives_one_sexp_mir_section() {
    let dir = tempfile::tempdir().expect("tempdir");
    let descriptor = caps_json(
        "mockmir",
        &schema_fixture(r#"{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#),
        if cfg!(feature = "run") {
            ""
        } else {
            r#", "supports_rational":true"#
        },
    );
    let document = run_mock_emit(dir.path(), "mockmir", &descriptor, &canned_prepare, None)
        .expect("external emit");
    assert!(document.contains("+++ sexp mir"), "{document}");
    assert!(!document.contains("+++ sexp hir"), "{document}");
}

#[cfg(all(unix, feature = "run"))]
#[test]
fn mir_rational_guard_preserves_program_only_and_rejects_carriers() {
    use radix_mir::sexp::serde_codec::{decode_document, encode_arena_document, encode_document};
    use radix_mir::{MirConstant, MirOperand, MirTerminatorKind};

    let tiers = schema_fixture(r#"{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#);
    let descriptor = caps_json("mirguard", &tiers, "");
    let dir = tempfile::tempdir().unwrap();
    let document = run_mock_emit(dir.path(), "mirguard", &descriptor, &canned_prepare, None)
        .expect("rational-free program-only MIR must reach the plugin");
    let split = radix::module::driver::split_frontmatter(&document).unwrap();
    let mut program = decode_document(split.mir_section().unwrap().content).unwrap();
    let rational = || MirConstant::Rational {
        numerator: "1".into(),
        denominator: "2".into(),
    };

    // Exercise both operand and switch-case traversal through the actual dispatch path.
    for switch in [false, true] {
        let block = &mut program.functions[0].blocks[0];
        block.terminator.kind = if switch {
            MirTerminatorKind::Switch {
                value: MirOperand::Constant(MirConstant::Int(0)),
                cases: vec![radix_mir::MirSwitchCase {
                    value: rational(),
                    target: block.id,
                }],
                default: block.id,
            }
        } else {
            MirTerminatorKind::Return(Some(MirOperand::Constant(rational())))
        };
        let payload = encode_document(&program).unwrap();
        let prepared = format!("+++ sexp mir\n{payload}\n");
        let dir = tempfile::tempdir().unwrap();
        let error = run_mock_emit(
            dir.path(),
            "mirguard",
            &descriptor,
            &|_, _| Ok(prepared.clone()),
            None,
        )
        .unwrap_err();
        assert!(error.contains("rational"), "{error}");
        assert!(!dir.path().join("received.fab").exists());
        assert!(!dir.path().join("out.txt").exists());
        if !switch {
            let opted_in = caps_json("mirguard", &tiers, r#", "supports_rational":true"#);
            let accepted = run_mock_emit(
                dir.path(),
                "mirguard",
                &opted_in,
                &|_, _| Ok(prepared.clone()),
                None,
            )
            .expect("rational-aware plugin accepts the document");
            assert!(accepted.contains("+++ sexp mir"));
        }
    }

    // Schema 2 has no arena fields: unexpected carriers must not be silently ignored.
    let plain = encode_document(&radix_mir::MirProgram::default()).unwrap();
    for field in ["types", "layouts"] {
        let payload = format!("{} ({field}))", plain.trim_end().strip_suffix(')').unwrap());
        let prepared = format!("+++ sexp mir\n{payload}\n");
        let dir = tempfile::tempdir().unwrap();
        let error = run_mock_emit(
            dir.path(),
            "mirguard",
            &descriptor,
            &|_, _| Ok(prepared.clone()),
            None,
        )
        .unwrap_err();
        assert!(error.contains("invalid MIR document"), "{error}");
        assert!(!dir.path().join("received.fab").exists());
    }

    // An otherwise empty self-contained document can carry a rational only in its arena.
    let mut types = radix_types::TypeTable::new();
    types.rational();
    let context = radix_mir::MirValidationContext::new(&types);
    let payload = encode_arena_document(&radix_mir::MirProgram::default(), &context).unwrap();
    radix_mir::sexp::serde_codec::decode_self_contained(&payload).unwrap();
    let prepared = format!("+++ sexp mir\n{payload}\n");
    let dir = tempfile::tempdir().unwrap();
    let error = run_mock_emit(
        dir.path(),
        "mirguard",
        &descriptor,
        &|_, _| Ok(prepared.clone()),
        None,
    )
    .unwrap_err();
    assert!(error.contains("rational"), "{error}");
    assert!(!dir.path().join("received.fab").exists());
}

#[cfg(unix)]
#[test]
fn mock_kir_plugin_receives_kir_profiled_section() {
    let dir = tempfile::tempdir().expect("tempdir");
    let descriptor = caps_json(
        "mockkir",
        &schema_fixture(r#"{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#),
        r#","kir_target":"cranelift""#,
    );
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_clone = std::sync::Arc::clone(&seen);
    let prepare = move |tier: Tier, request: &TierInput<'_>| {
        seen_clone
            .lock()
            .unwrap()
            .push(request.kir_profile.map(str::to_owned));
        canned_prepare(tier, request)
    };
    let document =
        run_mock_emit(dir.path(), "mockkir", &descriptor, &prepare, None).expect("external emit");
    assert!(document.contains("+++ sexp kir"), "{document}");
    assert_eq!(*seen.lock().unwrap(), vec![Some("cranelift".to_owned())]);
}

#[cfg(unix)]
#[test]
fn mock_hybrid_plugin_receives_hir_and_kir_sections() {
    let dir = tempfile::tempdir().expect("tempdir");
    let descriptor = caps_json(
        "mockhybrid",
        &schema_fixture(
            r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#,
        ),
        r#","kir_target":"metal""#,
    );
    let document = run_mock_emit(dir.path(), "mockhybrid", &descriptor, &canned_prepare, None)
        .expect("external emit");
    assert!(document.contains("+++ sexp hir"), "{document}");
    assert!(document.contains("+++ sexp kir"), "{document}");
    assert_eq!(document.matches("+++ toml").count(), 1, "{document}");
}

#[cfg(unix)]
#[test]
fn mock_plugin_refusal_fails_with_rendered_diagnostic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let descriptor = caps_json(
        "mockrefuse",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let refusal = r#"{"kind":"refusal","category":"E_PLUGIN","message":"no metal support"}"#;
    let error = run_mock_emit(
        dir.path(),
        "mockrefuse",
        &descriptor,
        &canned_prepare,
        Some(refusal),
    )
    .expect_err("refusal must fail the emit");
    assert!(error.contains("failed"), "{error}");
}

#[cfg(unix)]
#[test]
fn descriptor_target_mismatch_fails_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    // The binary is installed as faber-emit-other but declares target `elsewhere`.
    install_mock_plugin(
        dir.path(),
        "other",
        &caps_json(
            "elsewhere",
            &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
            "",
        ),
    );
    let received = dir.path().join("received.fab");
    let error = with_mock_env(dir.path(), &received, None, |stdin| {
        emit_with("other", "input.fab", stdin, None, &canned_prepare)
    })
    .expect_err("descriptor target mismatch must fail closed");
    assert!(error.contains("declares target"), "{error}");
    assert!(!received.exists(), "plugin must not be invoked");
}

#[cfg(unix)]
#[test]
fn protocol_mismatch_fails_before_invocation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let descriptor = caps_json(
        "badproto",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    )
    .replace("\"protocol_version\":1", "\"protocol_version\":9");
    install_mock_plugin(dir.path(), "badproto", &descriptor);
    let received = dir.path().join("received.fab");
    let error = with_mock_env(dir.path(), &received, None, |stdin| {
        emit_with("badproto", "input.fab", stdin, None, &canned_prepare)
    })
    .expect_err("protocol mismatch must fail closed");
    assert!(error.contains("protocol version"), "{error}");
    assert!(!received.exists(), "plugin must not be invoked");
}

#[cfg(unix)]
#[test]
fn plugin_output_is_drained_while_large_document_is_sent() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = caps_json(
        "flood",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#","supports_rational":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), descriptor).unwrap();
    write_executable(
        dir.path(),
        "faber-emit-flood",
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else head -c 262144 /dev/zero; cat > \"$MOCK_RECEIVED\"; fi\n",
    );
    let received = dir.path().join("received.fab");
    let output = dir.path().join("output");
    let prepare = |_: Tier, _: &TierInput<'_>| {
        Ok(format!(
            "+++ toml\n\n+++ sexp hir\n({})\n",
            "x".repeat(262144)
        ))
    };
    with_mock_env(dir.path(), &received, None, |_| {
        emit_with("flood", "input.fab", None, Some(&output), &prepare).unwrap();
    });
    assert_eq!(std::fs::metadata(output).unwrap().len(), 262144);
    assert!(std::fs::metadata(received).unwrap().len() > 262144);
}

#[cfg(unix)]
#[test]
fn early_plugin_refusal_does_not_lose_child_status() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = caps_json(
        "early",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#","supports_rational":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), descriptor).unwrap();
    write_executable(
        dir.path(),
        "faber-emit-early",
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else echo '{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"message\":\"early refusal\"}' >&2; exit 7; fi\n",
    );
    let received = dir.path().join("received.fab");
    let prepare = |_: Tier, _: &TierInput<'_>| {
        Ok(format!(
            "+++ toml\n\n+++ sexp hir\n({})\n",
            "x".repeat(262144)
        ))
    };
    let error = with_mock_env(dir.path(), &received, None, |_| {
        emit_with("early", "input.fab", None, None, &prepare).unwrap_err()
    });
    assert!(error.contains("failed"), "{error}");
}

#[cfg(windows)]
#[test]
fn windows_discovery_and_listing_accept_exe_suffix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("faber-emit-windowsmock.exe");
    std::fs::write(&path, b"mock").unwrap();
    std::fs::write(dir.path().join("faber-emit-windowsmock"), b"other").unwrap();
    let dirs = [dir.path().to_path_buf()];
    assert_eq!(discover_in("windowsmock", &dirs).unwrap(), path);
    let listed = discover_all_in(&dirs);
    assert!(
        listed
            .iter()
            .any(|plugin| plugin.name == "windowsmock" && plugin.path == path)
    );
}

#[cfg(unix)]
#[test]
fn distinct_build_verb_is_opt_in_and_refusal_does_not_publish() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.fab");
    let output = dir.path().join("source.x");
    let received = dir.path().join("received.fab");
    std::fs::write(&source, "original").unwrap();
    let tiers = schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#);
    for (name, extra, expected) in [
        ("legacy", "", "source"),
        ("modern", r#", "distinct_build_verb":true"#, "artifact"),
    ] {
        let descriptor = caps_json(name, &tiers, extra);
        std::fs::write(dir.path().join("caps.json"), descriptor).unwrap();
        write_executable(
            dir.path(),
            &format!("faber-emit-{name}"),
            "#!/bin/sh\ncase \"$1\" in\ncapabilities) cat \"$MOCK_CAPS\";;\nemit) cat > \"$MOCK_RECEIVED\"; printf source;;\nbuild) cat > \"$MOCK_RECEIVED\"; if [ -n \"$MOCK_REFUSE\" ]; then echo refusal >&2; exit 1; fi; printf artifact;;\nesac\n",
        );
        with_mock_env(dir.path(), &received, None, |_| {
            emit_with_mode(
                name,
                source.to_str().unwrap(),
                None,
                None,
                Some(dir.path()),
                false,
                None,
                |_| true,
                &canned_prepare,
            )
            .unwrap();
        });
        assert_eq!(std::fs::read_to_string(&output).unwrap(), expected);
        let document = std::fs::read_to_string(&received).unwrap();
        assert!(document.contains("+++ sexp hir"));
        if name == "modern" {
            let emit_output = dir.path().join("emitted");
            with_mock_env(dir.path(), &received, None, |_| {
                emit_with(
                    name,
                    source.to_str().unwrap(),
                    None,
                    Some(&emit_output),
                    &canned_prepare,
                )
                .unwrap();
            });
            assert_eq!(std::fs::read_to_string(emit_output).unwrap(), "source");
            with_mock_env(dir.path(), &received, Some("yes"), |_| {
                assert!(
                    emit_with_mode(
                        name,
                        source.to_str().unwrap(),
                        None,
                        None,
                        Some(dir.path()),
                        false,
                        None,
                        |_| true,
                        &canned_prepare
                    )
                    .is_err()
                );
            });
            assert_eq!(std::fs::read_to_string(&output).unwrap(), "artifact");
        }
    }
}

#[cfg(unix)]
#[test]
fn build_checks_capabilities_extension_and_input_collision() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.fab");
    std::fs::write(&source, "original").unwrap();
    let received = dir.path().join("received.fab");
    for (name, descriptor, expected) in [
        (
            "no-build",
            &schema_fixture(
                r#"{"protocol_version":1,"target":"no-build","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
            ),
            faber_cli::exit_status::UNAVAILABLE,
        ),
        (
            "bad-ext",
            &schema_fixture(
                r#"{"protocol_version":1,"target":"bad-ext","supports_build":true,"output_extension":"../out","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
            ),
            faber_cli::exit_status::CONFIG,
        ),
        (
            "same-file",
            &schema_fixture(
                r#"{"protocol_version":1,"target":"same-file","supports_build":true,"output_extension":"fab","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
            ),
            faber_cli::exit_status::CANT_CREATE,
        ),
    ] {
        install_mock_plugin(dir.path(), name, descriptor);
        let failure = with_mock_env(dir.path(), &received, None, |_| {
            emit_with_mode(
                name,
                source.to_str().unwrap(),
                None,
                None,
                Some(dir.path()),
                false,
                None,
                |_| true,
                &canned_prepare,
            )
            .unwrap_err()
        });
        assert_eq!(failure.status, expected, "{name}: {failure}");
        assert!(!received.exists(), "plugin must not run for {name}");
        assert_eq!(std::fs::read_to_string(&source).unwrap(), "original");
    }
}

#[cfg(unix)]
#[test]
fn build_replaces_hardlinked_output_without_truncating_source() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.fab");
    let output = dir.path().join("source.x");
    std::fs::write(&source, "original").unwrap();
    std::fs::hard_link(&source, &output).unwrap();
    let descriptor = caps_json(
        "linked",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    install_mock_plugin(dir.path(), "linked", &descriptor);
    with_mock_env(dir.path(), &dir.path().join("received.fab"), None, |_| {
        emit_with_mode(
            "linked",
            source.to_str().unwrap(),
            None,
            None,
            Some(dir.path()),
            false,
            None,
            |_| true,
            &canned_prepare,
        )
        .unwrap();
    });
    assert_eq!(std::fs::read_to_string(&source).unwrap(), "original");
    assert_eq!(std::fs::read_to_string(output).unwrap(), "emit ok\n");

    let no_extension = &schema_fixture(
        r#"{"protocol_version":1,"target":"native","supports_build":true,"output_extension":"","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    install_mock_plugin(dir.path(), "native", no_extension);
    with_mock_env(dir.path(), &dir.path().join("received.fab"), None, |_| {
        emit_with_mode(
            "native",
            source.to_str().unwrap(),
            None,
            None,
            Some(dir.path()),
            false,
            None,
            |_| true,
            &canned_prepare,
        )
        .unwrap();
    });
    assert_eq!(
        std::fs::read_to_string(dir.path().join("source")).unwrap(),
        "emit ok\n"
    );
}

#[cfg(unix)]
#[test]
fn package_dispatch_requires_advertised_package_and_supported_tiers() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    for (name, tiers, extra) in [(
        "no-package",
        &schema_fixture(r#"{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#),
        r#", "kir_target":"metal""#,
    )] {
        let descriptor = caps_json(name, tiers, extra);
        install_mock_plugin(dir.path(), name, &descriptor);
        let error = with_mock_env(dir.path(), &received, None, |_| {
            emit_with_mode(
                name,
                "input.fab",
                None,
                None,
                None,
                true,
                None,
                Tier::preparation_available,
                &canned_prepare,
            )
            .unwrap_err()
        });
        assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
        assert!(!received.exists());
    }
}

#[cfg(unix)]
#[test]
fn unavailable_later_tier_refuses_before_preparation_or_publication() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    let artifact = dir.path().join("previous.out");
    std::fs::write(&artifact, "previous artifact").unwrap();
    let descriptor = caps_json(
        "unavailable-tier",
        &schema_fixture(
            r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#,
        ),
        "",
    );
    install_mock_plugin(dir.path(), "unavailable-tier", &descriptor);
    let error = with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "unavailable-tier",
            "input.fab",
            None,
            Some(&artifact),
            None,
            false,
            None,
            |tier| tier == Tier::Hir,
            &|_, _| panic!("no tier should be prepared when the route is unavailable"),
        )
        .unwrap_err()
    });
    assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(error.contains("external mir tier preparation is unavailable"));
    assert!(!received.exists());
    assert_eq!(std::fs::read(&artifact).unwrap(), b"previous artifact");
}

#[cfg(unix)]
#[test]
fn unavailable_air_tier_refuses_before_preparation_or_publication() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    let artifact = dir.path().join("previous.out");
    std::fs::write(&artifact, "previous artifact").unwrap();
    let descriptor = caps_json(
        "unavailable-air",
        &schema_fixture(
            r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"air","schema_version":AIR_SCHEMA_FIXTURE}"#,
        ),
        "",
    );
    install_mock_plugin(dir.path(), "unavailable-air", &descriptor);
    let error = with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "unavailable-air",
            "input.fab",
            None,
            Some(&artifact),
            None,
            false,
            None,
            |tier| tier == Tier::Hir,
            &|_, _| panic!("no tier should be prepared when air preparation is unavailable"),
        )
        .unwrap_err()
    });
    assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(error.contains("external air tier preparation is unavailable"));
    assert!(!received.exists());
    assert_eq!(std::fs::read(&artifact).unwrap(), b"previous artifact");
}

#[cfg(unix)]
#[test]
fn unavailable_lir_tier_refuses_before_preparation_or_publication() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    let artifact = dir.path().join("previous.out");
    std::fs::write(&artifact, "previous artifact").unwrap();
    let descriptor = caps_json(
        "unavailable-lir",
        &schema_fixture(
            r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE}"#,
        ),
        "",
    );
    install_mock_plugin(dir.path(), "unavailable-lir", &descriptor);
    let error = with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "unavailable-lir",
            "input.fab",
            None,
            Some(&artifact),
            None,
            false,
            None,
            |tier| tier == Tier::Hir,
            &|_, _| panic!("no tier should be prepared when lir preparation is unavailable"),
        )
        .unwrap_err()
    });
    assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(error.contains("external lir tier preparation is unavailable"));
    assert!(!received.exists());
    assert_eq!(std::fs::read(&artifact).unwrap(), b"previous artifact");
}

#[test]
fn lir_tier_admits_package_dispatch_when_supported() {
    let caps: Capabilities = serde_json::from_str(&schema_fixture(
        r#"{"protocol_version":1,"target":"pkg-lir","supports_package":true,"input_tiers":["lir"],"schema_versions":{"lir":LIR_SCHEMA_FIXTURE}}"#,
    ))
    .unwrap();
    assert_eq!(caps.check_dispatch(true, false, |_| true).unwrap(), None);

    let no_pkg: Capabilities = serde_json::from_str(&schema_fixture(
        r#"{"protocol_version":1,"target":"single-lir","supports_package":false,"input_tiers":["lir"],"schema_versions":{"lir":LIR_SCHEMA_FIXTURE}}"#,
    ))
    .unwrap();
    let error = no_pkg.check_dispatch(true, false, |_| true).unwrap_err();
    assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(error.contains("does not support packages"), "{error}");
}

#[test]
fn route_advertising_observes_tier_preparation_features() {
    for (tier, schema, compiled, single, package, negotiated) in [
        (
            "hir",
            HIR_SCHEMA,
            cfg!(feature = "hir-fhir"),
            true,
            true,
            "",
        ),
        ("air", AIR_SCHEMA, cfg!(feature = "device"), true, false, ""),
        ("lir", LIR_SCHEMA, cfg!(feature = "lir"), true, true, ""),
        (
            "kir",
            KIR_SCHEMA,
            cfg!(all(feature = "run", feature = "kir")),
            true,
            true,
            r#", "kir_target":"metal""#,
        ),
        ("mir", MIR_SCHEMA, cfg!(feature = "run"), true, false, ""),
        (
            "mir",
            PACKAGE_MIR_SCHEMA,
            cfg!(feature = "run"),
            true,
            true,
            "",
        ),
    ] {
        for advertised in ["", r#", "supports_package":true"#] {
            let caps: Capabilities = serde_json::from_str(&caps_json(
                "featuretest",
                &format!(r#"{{"tier":"{tier}","schema_version":{schema}}}"#),
                &format!("{advertised}{negotiated}"),
            ))
            .unwrap();
            caps.validate().unwrap();
            assert_eq!(caps.supports_single_dispatch(), compiled && single);
            let actual_package = package && !advertised.is_empty();
            assert_eq!(caps.supports_package_dispatch(), compiled && actual_package);
            assert_eq!(
                caps.supports_build_dispatch(),
                compiled && (single || actual_package)
            );
        }
    }
}

#[test]
fn odin_is_routed_to_external_emitter_plugin() {
    assert!(!is_builtin_target("odin"));
}

#[cfg(unix)]
#[test]
fn odin_external_plugin_receives_sexp_hir_and_returns_output() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"odin","description":"Pure-Faber Odin emitter plugin","output_extension":"odin","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["hir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE}}"#,
    );
    let received = run_mock_emit(dir.path(), "odin", &descriptor, &canned_prepare, None)
        .expect("odin external emit should succeed");
    assert!(received.contains("+++ sexp hir"), "{received}");
    #[cfg(feature = "hir-fhir")]
    {
        let split = radix::module::driver::split_frontmatter(&received).unwrap();
        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    }

    let refusal_dir = tempfile::tempdir().unwrap();
    let refusal = r#"{"kind":"refusal","category":"not_yet","issue":"odin_target_unsupported_not_yet","target":"odin","shape":"printing a boolean","message":"unsupported on target odin: printing a boolean"}"#;
    let error = run_mock_emit(
        refusal_dir.path(),
        "odin",
        &descriptor,
        &canned_prepare,
        Some(refusal),
    )
    .expect_err("odin refusal must fail emit");
    assert!(error.contains("plugin refusal"), "{error}");
}

#[test]
fn basic_is_routed_to_external_emitter_plugin() {
    assert!(!is_builtin_target("basic"));
}

#[cfg(unix)]
#[test]
fn basic_external_plugin_receives_hybrid_hir_mir_and_returns_output() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"basic","description":"Pure-Faber Commodore 64 BASIC V2 emitter plugin","output_extension":"bas","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["hir","mir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE,"mir":MIR_SCHEMA_FIXTURE}}"#,
    );
    let received = run_mock_emit(dir.path(), "basic", &descriptor, &canned_prepare, None)
        .expect("basic external emit should succeed");
    assert!(received.contains("+++ sexp hir"), "{received}");
    #[cfg(feature = "hir-fhir")]
    {
        let split = radix::module::driver::split_frontmatter(&received).unwrap();
        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    }
    assert!(received.contains("+++ sexp mir"), "{received}");
    #[cfg(feature = "run")]
    {
        let split = radix::module::driver::split_frontmatter(&received).unwrap();
        radix_mir::sexp::serde_codec::decode_document(split.mir_section().unwrap().content)
            .unwrap();
    }

    let refusal_dir = tempfile::tempdir().unwrap();
    let refusal = r#"{"kind":"refusal","category":"unsupported","issue":"mir_basic_unsupported","target":"basic","shape":"recursion (CYCLE -> CYCLE)","message":"unsupported on target basic: recursion (CYCLE -> CYCLE)"}"#;
    let error = run_mock_emit(
        refusal_dir.path(),
        "basic",
        &descriptor,
        &canned_prepare,
        Some(refusal),
    )
    .expect_err("basic refusal must fail emit");
    assert!(error.contains("plugin refusal"), "{error}");
}

#[cfg(unix)]
#[test]
fn external_plugin_cache_splices_lean_model_and_preserves_proof() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"lean","description":"Mock Lean emitter","output_extension":"lean","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["hir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE},"cache_section":"lean model"}"#,
    );
    install_mock_plugin(dir.path(), "lean", &descriptor);

    let source_path = dir.path().join("kernel.fab");
    let initial = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ lean proof\ntheorem ok : True := trivial\n";
    std::fs::write(&source_path, initial).unwrap();

    let cache_lean = |refuse: Option<&str>| {
        with_mock_env(dir.path(), &received, refuse, |_| {
            emit_cache_with("lean", source_path.to_str().unwrap(), &canned_prepare)
        })
    };
    // Digests are required even for a HIR-only plugin. Without hir-fhir that
    // refusal happens before emit and must not panic inside the env lock.
    #[cfg(not(feature = "hir-fhir"))]
    {
        let error = cache_lean(None).expect_err("hir-fhir is required to stamp a lean model");
        assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
        assert!(
            error.to_string().contains("hir-fhir support is required"),
            "{error}"
        );
        assert!(!received.exists(), "unavailable lean cache must not emit");
        assert_eq!(std::fs::read_to_string(&source_path).unwrap(), initial);
        return;
    }
    #[cfg(feature = "hir-fhir")]
    {
        cache_lean(None).expect("lean --cache should splice lean model");
        let expected_stamp = radix::module::driver::portable_lean_freshness_stamp(
            "locale = \"en\"\n",
            "main {}\n",
            &[],
        );
        let after_first = std::fs::read_to_string(&source_path).unwrap();
        assert_eq!(
            after_first,
            format!(
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {{}}\n\n+++ lean model sha256:{expected_stamp}\nemit ok\n\n+++ lean proof\ntheorem ok : True := trivial\n"
            )
        );
        let split =
            radix::module::driver::split_frontmatter(&after_first).expect("spliced file splits");
        assert_eq!(
            split.lean_model_section().unwrap().digest,
            Some(expected_stamp.as_str())
        );
        assert_eq!(
            split.lean_proof_section().unwrap().content,
            "theorem ok : True := trivial\n"
        );
        let hir_only_received = std::fs::read_to_string(&received).unwrap();
        assert!(hir_only_received.contains("+++ sexp hir\n"));
        assert!(
            !hir_only_received.contains("+++ sexp air\n"),
            "HIR-only lean plugins must not receive AIR"
        );

        // Second --cache refresh is byte-identical.
        with_mock_env(dir.path(), &received, None, |_| {
            emit_cache_with("lean", source_path.to_str().unwrap(), &canned_prepare)
                .expect("second lean --cache should be idempotent");
        });
        assert_eq!(std::fs::read_to_string(&source_path).unwrap(), after_first);
    }
}

#[cfg(all(unix, feature = "device"))]
#[test]
fn invalid_prepared_air_refuses_before_plugin() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"aircheck","supports_build":true,"distinct_build_verb":true,"input_tiers":["hir","air"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE,"air":AIR_SCHEMA_FIXTURE},"cache_section":"lean model"}"#,
    );
    install_mock_plugin(dir.path(), "aircheck", &descriptor);
    let received = dir.path().join("received");
    let artifact = dir.path().join("artifact");
    let source = dir.path().join("source.fab");
    let original = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ lean model\nold cache\n";
    let cases = [
        "(air (schema 99) (types) (origins) (functions) (companions))",
        "(air (schema 1) (types) (origins) (functions))",
        "(air (schema 1) (types) (types) (origins) (functions) (companions))",
        "(air (schema 1) (types (t0 (tensor t99 (2)))) (origins) (functions) (companions))",
        "(air (schema 1) (types) (origins) (functions) (companions))\n+++ sexp air stamped\n(air (schema 1) (types) (origins) (functions) (companions))",
    ];
    let graph = cases[3];
    radix::module::air::sexp::decode_document(graph, &mut radix::lexer::Interner::new())
        .expect("graph fixture must pass structural decoding");
    assert!(
        radix::module::air::sexp::decode_document_validated(
            graph,
            &mut radix::lexer::Interner::new()
        )
        .is_err()
    );
    for body in cases {
        std::fs::write(&received, "not invoked").unwrap();
        std::fs::write(&artifact, "old artifact").unwrap();
        std::fs::write(&source, original).unwrap();
        let prepare = |tier: Tier, request: &TierInput<'_>| {
            if tier == Tier::Air {
                Ok(format!("+++ sexp air\n{body}\n"))
            } else {
                canned_prepare(tier, request)
            }
        };
        with_mock_env(dir.path(), &received, None, |_| {
            let error =
                emit_with("aircheck", source.to_str().unwrap(), None, None, &prepare).unwrap_err();
            assert!(
                error.contains("AIR") || error.contains("duplicate"),
                "{body}: {error:?}"
            );
            for build in [false, true] {
                let error = emit_with_mode(
                    "aircheck",
                    source.to_str().unwrap(),
                    None,
                    Some(&artifact),
                    build.then_some(dir.path()),
                    false,
                    None,
                    |_| true,
                    &prepare,
                )
                .unwrap_err();
                assert!(
                    error.contains("AIR") || error.contains("duplicate"),
                    "{body}: {error:?}"
                );
            }
            let error =
                emit_cache_with("aircheck", source.to_str().unwrap(), &prepare).unwrap_err();
            assert!(
                error.contains("AIR") || error.contains("duplicate"),
                "{body}: {error:?}"
            );
        });
        assert_eq!(
            std::fs::read_to_string(&received).unwrap(),
            "not invoked",
            "{body}"
        );
        assert_eq!(
            std::fs::read_to_string(&artifact).unwrap(),
            "old artifact",
            "{body}"
        );
        assert_eq!(
            std::fs::read_to_string(&source).unwrap(),
            original,
            "{body}"
        );
    }
}

#[cfg(all(unix, feature = "device"))]
#[test]
fn lean_plugin_requesting_hir_and_air_caches_lean_model() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"lean-air","description":"Mock Lean emitter","output_extension":"lean","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["hir","air"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE,"air":AIR_SCHEMA_FIXTURE},"cache_section":"lean model"}"#,
    );
    install_mock_plugin(dir.path(), "lean-air", &descriptor);

    let source_path = dir.path().join("kernel.fab");
    let initial = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ lean proof\ntheorem ok : True := trivial\n";
    std::fs::write(&source_path, initial).unwrap();

    let hybrid = with_mock_env(dir.path(), &received, None, |_| {
        emit_with_options(
            EmitRequest {
                target: "lean-air",
                input: source_path.to_str().unwrap(),
                stdin: None,
                output: None,
                build_dir: None,
                cache: true,
                package: false,
                emit_library: false,
                asm: false,
                library_home: None,
                rational: None,
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
                with_tests: false,
                locale: None,
                release: false,
                sealed_ir_eligible: false,
                destination: OutputDestination::Stdout,
            },
            Tier::preparation_available,
            &canned_prepare,
        )
    });
    // Real tier gates: HIR needs hir-fhir and AIR needs device. Either gap is
    // unavailable before emit, and the authored file stays untouched.
    #[cfg(not(all(feature = "hir-fhir", feature = "device")))]
    {
        let error = hybrid.expect_err("hybrid lean cache requires hir-fhir and device");
        assert_eq!(error.status, faber_cli::exit_status::UNAVAILABLE);
        assert!(error.to_string().contains("unavailable"), "{error}");
        assert!(!received.exists(), "unavailable hybrid cache must not emit");
        assert_eq!(std::fs::read_to_string(&source_path).unwrap(), initial);
        return;
    }
    #[cfg(all(feature = "hir-fhir", feature = "device"))]
    {
        hybrid.expect("lean --cache with hir+air should splice lean model");
        let document = std::fs::read_to_string(&received).unwrap();
        let split = radix::module::driver::split_frontmatter(&document).unwrap();
        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
        assert!(document.contains(&format!("+++ sexp air\n{VALID_AIR}")));
        let expected_stamp = radix::module::driver::portable_lean_freshness_stamp(
            "locale = \"en\"\n",
            "main {}\n",
            &[],
        );
        let after = std::fs::read_to_string(&source_path).unwrap();
        assert!(
            after.contains(&format!(
                "+++ lean model sha256:{expected_stamp}\nemit ok\n"
            )),
            "unexpected cached file:\n{after}"
        );
        assert!(after.contains("+++ lean proof\ntheorem ok : True := trivial\n"));
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn external_plugin_cache_stamps_imported_interface_digests_under_hir_fhir() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"lean-imp","description":"Mock Lean emitter","output_extension":"lean","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["hir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE},"cache_section":"lean model"}"#,
    );
    install_mock_plugin(dir.path(), "lean-imp", &descriptor);

    // Sibling provider: digests must be resolved under HirFhir (not HirRust) so
    // ordinary Faber imports stay untargeted and portable_hir_imported_interface_digests
    // can prove freshness.
    std::fs::write(
        dir.path().join("provider.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn answer() → signed {\n    return 42\n}\n",
    )
    .unwrap();
    let source_path = dir.path().join("kernel.fab");
    let initial = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./provider\" let provider\n\nmain {}\n";
    std::fs::write(&source_path, initial).unwrap();

    with_mock_env(dir.path(), &received, None, |_| {
        emit_cache_with("lean-imp", source_path.to_str().unwrap(), &canned_prepare)
            .expect("lean --cache with sibling import should stamp under HirFhir");
    });
    let after = std::fs::read_to_string(&source_path).unwrap();
    let split = radix::module::driver::split_frontmatter(&after).expect("spliced file splits");
    let stamp = split
        .lean_model_section()
        .expect("lean model")
        .digest
        .expect("freshness stamp");
    let body_only = radix::module::driver::portable_lean_freshness_stamp(
        "locale = \"en\"\n",
        "import from \"./provider\" let provider\n\nmain {}\n",
        &[],
    );
    assert_ne!(
        stamp, body_only,
        "imported-interface digests must change the Lean freshness stamp"
    );
    assert!(
        after.contains(&format!("+++ lean model sha256:{stamp}\nemit ok\n")),
        "unexpected cached file:\n{after}"
    );
}

#[cfg(unix)]
#[test]
fn external_plugin_cache_fails_closed_on_missing_or_invalid_cache_section_and_ir_only() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.fab");
    let source_path = dir.path().join("prog.fab");
    let original = "+++ faber\nmain {}\n";
    std::fs::write(&source_path, original).unwrap();

    // Plugin without `cache_section` fails closed before running the plugin.
    let no_cache_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"nocache","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    install_mock_plugin(dir.path(), "nocache", &no_cache_desc);
    let err = with_mock_env(dir.path(), &received, None, |_| {
        emit_cache_with("nocache", source_path.to_str().unwrap(), &canned_prepare).unwrap_err()
    });
    assert_eq!(err.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(!received.exists());
    assert_eq!(std::fs::read_to_string(&source_path).unwrap(), original);

    // Unknown `cache_section` fails closed in capabilities validation.
    let bad_cache_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"badcache","cache_section":"yaml notes","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    install_mock_plugin(dir.path(), "badcache", &bad_cache_desc);
    let err = with_mock_env(dir.path(), &received, None, |_| {
        emit_cache_with("badcache", source_path.to_str().unwrap(), &canned_prepare).unwrap_err()
    });
    assert_eq!(err.status, faber_cli::exit_status::SOFTWARE);
    assert!(
        err.to_string().contains("unsupported cache_section"),
        "{err}"
    );
    assert!(!received.exists());

    // IR-only file (no authored program section) is refused without modifying the file.
    let lean_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"lean2","cache_section":"lean model","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    install_mock_plugin(dir.path(), "lean2", &lean_desc);
    let ir_only_path = dir.path().join("ir_only.fab");
    let ir_only = "+++ sexp hir\n(hir)\n";
    std::fs::write(&ir_only_path, ir_only).unwrap();
    let err = with_mock_env(dir.path(), &received, None, |_| {
        emit_cache_with("lean2", ir_only_path.to_str().unwrap(), &canned_prepare).unwrap_err()
    });
    assert_eq!(err.status, faber_cli::exit_status::DATA_ERROR);
    assert!(!received.exists());
    assert_eq!(std::fs::read_to_string(&ir_only_path).unwrap(), ir_only);

    // Plugin refusal needs a stamped cache setup, which requires hir-fhir.
    // Without that feature the route is unavailable before emit.
    let refusal = r#"{"kind":"refusal","category":"unsupported","issue":"lean_unsupported","target":"lean2","shape":"async","message":"unsupported on target lean2: async"}"#;
    #[cfg(feature = "hir-fhir")]
    {
        let err = with_mock_env(dir.path(), &received, Some(refusal), |_| {
            emit_cache_with("lean2", source_path.to_str().unwrap(), &canned_prepare).unwrap_err()
        });
        assert!(err.to_string().contains("plugin refusal"), "{err}");
        assert_eq!(std::fs::read_to_string(&source_path).unwrap(), original);
    }
    #[cfg(not(feature = "hir-fhir"))]
    {
        let err = with_mock_env(dir.path(), &received, Some(refusal), |_| {
            emit_cache_with("lean2", source_path.to_str().unwrap(), &canned_prepare).unwrap_err()
        });
        assert_eq!(err.status, faber_cli::exit_status::UNAVAILABLE);
        assert!(
            err.to_string().contains("hir-fhir support is required"),
            "{err}"
        );
        assert!(!received.exists(), "digest refusal must not emit");
        assert_eq!(std::fs::read_to_string(&source_path).unwrap(), original);
    }
}

#[cfg(unix)]
#[test]
fn rust_target_routes_through_external_emitter_plugin() {
    // `--target rust` must not be a builtin FaberCliTarget so `faber emit -t rust`,
    // `faber build -t rust`, and `faber targets` route cleanly to `faber-emit-rust`.
    assert!(
        !is_builtin_target("rust"),
        "rust must dispatch through the external emitter plugin boundary"
    );

    // When `faber-emit-rust` is absent, discovery prints the scoped install hint.
    let empty = tempfile::tempdir().unwrap();
    let missing = discover_in("rust", &[empty.path().to_path_buf()])
        .expect_err("absent faber-emit-rust must fail discovery");
    assert!(
        missing.contains("faber library install @faberlang/faber-emit-rust"),
        "missing-plugin error must print scoped install hint: {missing}"
    );

    // When `faber-emit-rust` is installed, `discover_all_in` finds it and `emit`
    // delivers the `+++ sexp hir` document cleanly.
    let dir = tempfile::tempdir().unwrap();
    let rust_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"rust","description":"Rust HIR emitter","output_extension":"rs","supports_package":true,"supports_build":true,"distinct_build_verb":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let received = run_mock_emit(dir.path(), "rust", &rust_desc, &canned_prepare, None)
        .expect("rust external plugin emit should succeed");
    assert!(
        received.contains("+++ sexp hir"),
        "rust plugin should receive HIR document: {received}"
    );
    let discovered = discover_all_in(&[dir.path().to_path_buf()]);
    assert!(
        discovered.iter().any(|item| item.name == "rust"),
        "discover_all_in must include installed faber-emit-rust"
    );
}

#[cfg(unix)]
#[test]
fn c_target_routes_through_external_emitter_plugin() {
    assert!(
        !is_builtin_target("c"),
        "c must dispatch through the external emitter plugin boundary"
    );

    let empty = tempfile::tempdir().unwrap();
    let missing = discover_in("c", &[empty.path().to_path_buf()])
        .expect_err("absent faber-emit-c must fail discovery");
    assert!(
        missing.contains("faber library install @faberlang/faber-emit-c"),
        "missing-plugin error must print scoped install hint: {missing}"
    );

    let dir = tempfile::tempdir().unwrap();
    let c_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"c","description":"C HIR emitter","output_extension":"","supports_package":true,"supports_build":true,"distinct_build_verb":true,"host_float_widen":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let received = run_mock_emit(dir.path(), "c", &c_desc, &canned_prepare, None)
        .expect("c external plugin emit should succeed");
    assert!(
        received.contains("+++ sexp hir"),
        "c plugin should receive HIR document: {received}"
    );
    let discovered = discover_all_in(&[dir.path().to_path_buf()]);
    assert!(
        discovered.iter().any(|item| item.name == "c"),
        "discover_all_in must include installed faber-emit-c"
    );
}

#[cfg(unix)]
#[test]
fn ts_target_routes_through_external_emitter_plugin() {
    for spelling in ["ts", "typescript"] {
        assert!(
            !is_builtin_target(spelling),
            "`{spelling}` must dispatch through the external emitter plugin boundary"
        );
    }

    let empty = tempfile::tempdir().unwrap();
    let missing = discover_in("ts", &[empty.path().to_path_buf()])
        .expect_err("absent faber-emit-ts must fail discovery");
    assert!(
        missing.contains("faber library install @faberlang/faber-emit-ts"),
        "missing-plugin error must print scoped install hint: {missing}"
    );

    let dir = tempfile::tempdir().unwrap();
    let ts_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"ts","description":"TypeScript HIR emitter","output_extension":"mjs","supports_package":true,"supports_build":true,"distinct_build_verb":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let received = run_mock_emit(dir.path(), "ts", &ts_desc, &canned_prepare, None)
        .expect("ts external plugin emit should succeed");
    assert!(
        received.contains("+++ sexp hir"),
        "ts plugin should receive HIR document: {received}"
    );
    let discovered = discover_all_in(&[dir.path().to_path_buf()]);
    assert!(
        discovered.iter().any(|item| item.name == "ts"),
        "discover_all_in must include installed faber-emit-ts"
    );
}

#[cfg(unix)]
#[test]
fn go_target_routes_through_external_emitter_plugin() {
    assert!(
        !is_builtin_target("go"),
        "`go` must dispatch through the external emitter plugin boundary"
    );

    let empty = tempfile::tempdir().unwrap();
    let missing = discover_in("go", &[empty.path().to_path_buf()])
        .expect_err("absent faber-emit-go must fail discovery");
    assert!(
        missing.contains("faber library install @faberlang/faber-emit-go"),
        "missing-plugin error must print scoped install hint: {missing}"
    );

    let dir = tempfile::tempdir().unwrap();
    let go_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"go","description":"Go HIR emitter","output_extension":"go","supports_package":true,"supports_build":true,"distinct_build_verb":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let received = run_mock_emit(dir.path(), "go", &go_desc, &canned_prepare, None)
        .expect("go external plugin emit should succeed");
    assert!(
        received.contains("+++ sexp hir"),
        "go plugin should receive HIR document: {received}"
    );
    let discovered = discover_all_in(&[dir.path().to_path_buf()]);
    assert!(
        discovered.iter().any(|item| item.name == "go"),
        "discover_all_in must include installed faber-emit-go"
    );
}

#[cfg(unix)]
#[test]
fn swift_target_routes_through_external_emitter_plugin() {
    assert!(
        !is_builtin_target("swift"),
        "`swift` must dispatch through the external emitter plugin boundary"
    );

    let empty = tempfile::tempdir().unwrap();
    let missing = discover_in("swift", &[empty.path().to_path_buf()])
        .expect_err("absent faber-emit-swift must fail discovery");
    assert!(
        missing.contains("faber library install @faberlang/faber-emit-swift"),
        "missing-plugin error must print scoped install hint: {missing}"
    );

    let dir = tempfile::tempdir().unwrap();
    let swift_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"swift","description":"Swift HIR emitter","output_extension":"","supports_package":true,"supports_build":true,"distinct_build_verb":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let received = run_mock_emit(dir.path(), "swift", &swift_desc, &canned_prepare, None)
        .expect("swift external plugin emit should succeed");
    assert!(
        received.contains("+++ sexp hir"),
        "swift plugin should receive HIR document: {received}"
    );
    let discovered = discover_all_in(&[dir.path().to_path_buf()]);
    assert!(
        discovered.iter().any(|item| item.name == "swift"),
        "discover_all_in must include installed faber-emit-swift"
    );
}

#[cfg(unix)]
#[test]
fn python_target_routes_through_external_emitter_plugin() {
    assert!(
        !is_builtin_target("python"),
        "`python` must dispatch through the external emitter plugin boundary"
    );

    let empty = tempfile::tempdir().unwrap();
    let missing = discover_in("python", &[empty.path().to_path_buf()])
        .expect_err("absent faber-emit-python must fail discovery");
    assert!(
        missing.contains("faber library install @faberlang/faber-emit-python"),
        "missing-plugin error must print scoped install hint: {missing}"
    );

    let dir = tempfile::tempdir().unwrap();
    let python_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"python","description":"Python HIR emitter","output_extension":"py","supports_package":true,"supports_build":true,"package_files_v1":true,"distinct_build_verb":true,"host_float_widen":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let received = run_mock_emit(dir.path(), "python", &python_desc, &canned_prepare, None)
        .expect("python external plugin emit should succeed");
    assert!(
        received.contains("+++ sexp hir"),
        "python plugin should receive HIR document: {received}"
    );
    let discovered = discover_all_in(&[dir.path().to_path_buf()]);
    assert!(
        discovered.iter().any(|item| item.name == "python"),
        "discover_all_in must include installed faber-emit-python"
    );
}

#[cfg(unix)]
#[test]
fn wasm_target_and_legacy_spellings_route_through_external_emitter_plugin() {
    for spelling in ["wasm", "wasm-text", "wat"] {
        assert!(
            !is_builtin_target(spelling),
            "`{spelling}` must dispatch through the external emitter plugin boundary"
        );
    }

    let dir = tempfile::tempdir().unwrap();
    let wasm_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"wasm","description":"WebAssembly MIR emitter","output_extension":"wasm","supports_package":true,"supports_build":true,"distinct_build_verb":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    install_mock_plugin(dir.path(), "wasm", &wasm_desc);
    let dirs = [dir.path().to_path_buf()];
    let received = dir.path().join("received.fab");
    with_mock_env(dir.path(), &received, None, |_| {
        for spelling in ["wasm", "wasm-text", "wat"] {
            let found = discover_in(spelling, &dirs).unwrap_or_else(|err| {
                panic!("`{spelling}` should resolve to faber-emit-wasm: {err}")
            });
            assert_eq!(found, dir.path().join("faber-emit-wasm"));
            let caps = capabilities(&found, spelling)
                .unwrap_or_else(|err| panic!("`{spelling}` should accept target `wasm`: {err}"));
            assert_eq!(caps.target, "wasm");
        }
    });

    let discovered = discover_all_in(&dirs);
    assert!(
        discovered.iter().any(|item| item.name == "wasm"),
        "discover_all_in must include installed faber-emit-wasm"
    );

    let compat_dir = tempfile::tempdir().unwrap();
    let compat_desc = schema_fixture(
        r#"{"protocol_version":1,"target":"wasm","description":"WebAssembly HIR emitter","output_extension":"wasm","supports_package":true,"supports_build":true,"distinct_build_verb":true,"package_omit_local_providers":true,"package_compact_hir":true,"package_bfab_versions":[1],"package_module_digests":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    install_mock_plugin(compat_dir.path(), "wasm", &compat_desc);
    with_mock_env(dir.path(), &received, None, |_| {
        let legacy_caps = capabilities(&dir.path().join("faber-emit-wasm"), "wasm").unwrap();
        assert!(!legacy_caps.package_omit_local_providers);
        assert!(!legacy_caps.package_compact_hir);
        assert!(legacy_caps.package_bfab_versions.is_empty());
        assert!(!legacy_caps.package_module_digests);
        assert_eq!(legacy_caps.negotiate_package_bfab_version(), None);
    });
    with_mock_env(compat_dir.path(), &received, None, |_| {
        let compat_caps = capabilities(&compat_dir.path().join("faber-emit-wasm"), "wasm").unwrap();
        assert!(compat_caps.package_omit_local_providers);
        assert!(compat_caps.package_compact_hir);
        assert_eq!(compat_caps.package_bfab_versions, vec![1]);
        assert!(compat_caps.package_module_digests);
        assert_eq!(compat_caps.negotiate_package_bfab_version(), Some(1));
    });
}

#[cfg(all(unix, feature = "lir"))]
#[test]
fn lir_fixture_plugin_proves_analyze_lower_validate_encode_pipe() {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("scalar.fab");
    let source =
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio id(i64 a) → i64 {\n    redde a\n}\n";
    std::fs::write(&source_path, source).unwrap();

    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"fixturelir","description":"Fixture LIR emitter","output_extension":"s","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["lir"],"schema_versions":{"lir":LIR_SCHEMA_FIXTURE}}"#,
    );
    install_mock_plugin(dir.path(), "fixturelir", &descriptor);

    let received = dir.path().join("received.fab");
    let output = dir.path().join("out.s");
    with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "fixturelir",
            source_path.to_str().unwrap(),
            None,
            Some(&output),
            None,
            false,
            None,
            Tier::preparation_available,
            &|tier, request| {
                assert_eq!(tier, Tier::Lir);
                let text = std::fs::read_to_string(request.input).expect("read source");
                let config = faber_cli::package::product_locale_base()
                    .with_target(radix::module::codegen::Target::MirStepper);
                radix::services::emit_portable_lir_document(request.input, &text, config)
                    .map(|out| out.text)
                    .map_err(|messages| {
                        Failure::new(faber_cli::exit_status::DATA_ERROR, messages.join("\n"))
                    })
            },
        )
        .expect("fixture LIR plugin emit must succeed");
    });

    assert_eq!(std::fs::read_to_string(&output).unwrap(), "emit ok\n");
    let piped = std::fs::read_to_string(&received).unwrap();
    assert!(piped.starts_with("+++ toml\n"), "{piped}");
    assert!(piped.contains("+++ sexp lir\n"), "{piped}");
    let split = radix::module::driver::split_frontmatter(&piped).expect("valid bundled .fab");
    let lir_section = split.lir_section().expect("bundled lir section");
    let program = radix_lir::sexp::decode(lir_section.content).expect("valid LIR sexp payload");
    radix_lir::validate(&program).expect("piped LIR must validate");
    assert!(
        program
            .functions
            .iter()
            .any(|func| func.name.contains("id")),
        "expected lowered `id` function in piped LIR: {:?}",
        program
            .functions
            .iter()
            .map(|func| &func.name)
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "lir")]
#[test]
fn wasm32_document_preparation_matches_sealed_lir_for_file_and_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scalar.fab");
    let source = "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn add32(wrapping<i32> a, wrapping<i32> b) → wrapping<i32> { return a + b }\n";
    std::fs::write(&path, source).unwrap();
    let home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
    for (input, stdin) in [
        (path.to_str().unwrap(), None),
        ("-", Some(source.as_bytes())),
    ] {
        for canonical in [false, true] {
            let request = TierInput {
                input,
                stdin,
                standalone_air: false,
                emit_library: false,
                host_float_widen: false,
                hir_canonical: false,
                lir_canonical: canonical,
                mir_arena: false,
                kir_profile: None,
                locale: Some("en"),
            };
            let sealed = super::super::emit_lir::prepare_sealed_lir_program(
                input,
                stdin,
                Some(&home),
                Some("en"),
                canonical,
                true,
            )
            .unwrap();
            let document =
                prepare_external_tier("wasm32", Tier::Lir, &request, Some(&home)).unwrap();
            let expected = if canonical {
                radix_lir::sexp::format_section_canonical(&sealed)
            } else {
                radix_lir::sexp::format_section(&sealed)
            };
            assert_eq!(document, expected);
            radix_lir::validate(&sealed).expect("wasm32 LIR validates");
        }
    }
    assert!(
        super::super::emit_lir::prepare_sealed_lir_program(
            "-",
            None,
            Some(&home),
            None,
            false,
            true,
        )
        .is_err()
    );
    assert!(
        super::super::emit_lir::prepare_sealed_lir_program(
            "-",
            Some(&[0xff]),
            Some(&home),
            None,
            false,
            true,
        )
        .is_err()
    );
}

#[cfg(feature = "lir")]
#[test]
fn wasm32_document_preparation_links_package_modules() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("faber.toml"), "[package]\nname = \"wasm32-linked\"\nedition = \"balbus\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n").unwrap();
    std::fs::write(dir.path().join("main.fab"), "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"./kit\"\n@ public\nfn entry(i32 a) → i32 { return kit.value(a) }\n").unwrap();
    std::fs::write(
        dir.path().join("kit.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn value(i32 a) → i32 { return a }\n",
    )
    .unwrap();
    let home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let program = super::super::emit_lir::prepare_sealed_lir_program(
        dir.path().to_str().unwrap(),
        None,
        Some(&home),
        Some("en"),
        true,
        true,
    )
    .unwrap();
    radix_lir::validate(&program).expect("linked wasm32 LIR validates");
    assert!(program.functions.len() >= 2);
}

#[cfg(all(unix, feature = "lir"))]
#[test]
fn wasm32_lir_and_kir_use_one_document_without_hir_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"wasm32","output_extension":"wasm","kir_target":"cranelift","supports_package":true,"supports_build":true,"supports_rational":true,"input_tiers":[{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE},{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}]}"#,
    );
    install_mock_plugin(dir.path(), "wasm32", &descriptor);
    let received = dir.path().join("received.fab");
    let output = dir.path().join("out.wasm");
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/module-qualified-names");
    for build in [false, true] {
        let prepared = std::cell::RefCell::new(Vec::new());
        with_mock_env(dir.path(), &received, None, |_| {
            emit_with_mode(
                "wasm32",
                package.to_str().unwrap(),
                None,
                (!build).then_some(output.as_path()),
                build.then_some(dir.path()),
                true,
                None,
                |_| true,
                &|tier, request| {
                    assert_eq!(request.input, package.to_str().unwrap());
                    prepared.borrow_mut().push(tier);
                    canned_prepare(tier, request)
                },
            )
            .unwrap();
        });
        assert_eq!(*prepared.borrow(), vec![Tier::Lir, Tier::Kir]);
        let document = std::fs::read_to_string(&received).unwrap();
        assert!(document.contains("+++ sexp lir\n"));
        assert!(document.contains("+++ sexp kir\n"));
        assert!(!document.contains("+++ sexp hir\n"));
    }
}

#[cfg(all(unix, feature = "lir", feature = "hir-fhir"))]
#[test]
fn wasm32_lir_rejects_a_hybrid_hir_request_before_preparation() {
    let dir = tempfile::tempdir().unwrap();
    let descriptor = caps_json(
        "wasm32",
        &schema_fixture(
            r#"{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE},{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#,
        ),
        "",
    );
    let error = run_mock_emit(
        dir.path(),
        "wasm32",
        &descriptor,
        &|_, _| panic!("must reject before preparing either tier"),
        None,
    )
    .unwrap_err();
    assert!(error.contains("whole-program LIR"));
    assert!(!dir.path().join("received.fab").exists());
    assert!(!dir.path().join("out.txt").exists());
}

#[cfg(all(unix, feature = "lir"))]
#[test]
fn wasm32_lir_sealed_build_links_imports_and_honors_browser_manifest() {
    use faber_emitter_api::{
        EmitterError, EmitterInput, EmitterPayload, EmitterRequest, InProcessEmitter,
    };

    // Registration is process-wide. Never leave a mock wasm32 provider in the test runner.
    const CHILD: &str = "FABER_TEST_WASM32_LIR_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                std::thread::current().name().unwrap(),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    struct Fixture;
    impl InProcessEmitter for Fixture {
        fn target(&self) -> &'static str {
            "wasm32"
        }
        fn supports_sealed_ir(&self) -> bool {
            true
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(schema_fixture(
                r#"{"protocol_version":1,"target":"wasm32","output_extension":"wasm","supports_package":true,"supports_build":true,"supports_rational":true,"input_tiers":[{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE}]}"#,
            ))
        }
        fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            let EmitterInput::SealedIr(ir) = request.input else {
                panic!("expected sealed linked LIR")
            };
            let program = ir.downcast_ref::<radix_lir::Program>().expect("LIR only");
            radix_lir::validate(program).unwrap();
            assert!(program.functions.iter().any(|f| f.name.contains("twice")));
            Ok(EmitterPayload::bytes(b"\0asm\x01\0\0\0".to_vec()))
        }
    }
    faber_emitter_api::register(&Fixture);
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let out = dir.path().join("out");
    std::fs::create_dir(&pkg).unwrap();
    std::fs::create_dir(&out).unwrap();
    std::fs::write(
        pkg.join("helper.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn twice(i32 x) → i32 { return x + x }\n",
    )
    .unwrap();
    std::fs::write(pkg.join("main.fab"), "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"./helper\"\nmain { let _ ? ← helper.twice(21) }\n").unwrap();
    for (target, browser) in [("wasm", false), ("wasm", true), ("wasm32", true)] {
        if out.join("browser.mjs").exists() {
            std::fs::remove_file(out.join("browser.mjs")).unwrap();
        }
        std::fs::write(pkg.join("faber.toml"), format!("[package]\nname = \"pkg\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n[target.{target}]\nbrowser = {browser}\n")).unwrap();
        let artifact = external_build_with_options(
            "wasm32",
            pkg.to_str().unwrap(),
            &out,
            true,
            None,
            false,
            false,
            Some("en"),
            false,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            artifact,
            out.join(if browser { "browser.mjs" } else { "pkg.wasm" })
        );
        assert_eq!(out.join("browser.mjs").exists(), browser);
        assert_eq!(
            std::fs::read(out.join("pkg.wasm")).unwrap(),
            b"\0asm\x01\0\0\0"
        );
    }
    let output = out.join("emit.wasm");
    emit(
        "wasm32",
        pkg.to_str().unwrap(),
        None,
        Some(&output),
        None,
        true,
        false,
        None,
    )
    .unwrap();
    assert_eq!(std::fs::read(output).unwrap(), b"\0asm\x01\0\0\0");
}

#[path = "emitter_package_test.rs"]
mod package_tests;

#[test]
fn standalone_air_negotiation_is_opt_in_and_requires_air() {
    let mut caps: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"tensor","input_tiers":["air"],"schema_versions":{"air":1},"standalone_air":true}"#,
    ).unwrap();
    caps.validate().unwrap();
    assert!(caps.standalone_air);
    caps.input_tiers[0].tier = Tier::Hir;
    assert!(caps.validate().unwrap_err().contains("standalone_air"));
    let ordinary: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"tensor","input_tiers":["air"],"schema_versions":{"air":1}}"#,
    ).unwrap();
    assert!(!ordinary.standalone_air);
}

#[cfg(unix)]
#[test]
fn stablehlo_aliases_request_standalone_air() {
    let descriptor = r#"{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","input_tiers":["air"],"schema_versions":{"air":1},"standalone_air":true}"#;
    let caps: Capabilities = serde_json::from_str(descriptor).unwrap();
    let mut preview = caps.clone();
    preview.standalone_air = false;
    assert!(preview.validate().is_err());
    assert!(!caps.supports_build && !caps.supports_run && !caps.supports_package);
    assert_eq!(caps.output_extension, "mlir");
    for spelling in ["stablehlo", "tpu", "xla"] {
        assert!(!is_builtin_target(spelling));
        let dir = tempfile::tempdir().unwrap();
        install_mock_plugin(dir.path(), "stablehlo", descriptor);
        let dirs = [dir.path().to_path_buf()];
        let found = discover_in(spelling, &dirs).unwrap();
        assert_eq!(found, dir.path().join("faber-emit-stablehlo"));
        let received = dir.path().join("received.fab");
        let output = dir.path().join("out.mlir");
        with_mock_env(dir.path(), &received, None, |stdin| {
            emit_with(
                spelling,
                "input.fab",
                stdin,
                Some(&output),
                &|tier, request| {
                    assert_eq!(tier, Tier::Air);
                    assert!(request.standalone_air);
                    canned_prepare(tier, request)
                },
            )
        })
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(received)
                .unwrap()
                .matches("+++ sexp air")
                .count(),
            1
        );
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn plugin_rational_requires_explicit_opt_in_before_spawn() {
    let source = "+++\nlocale = \"en\"\n+++\n\nfn example() → i32 { return 1 }\n";
    let session = radix::module::driver::Session::new(
        radix::module::driver::Config::default().with_dev_locale_root(),
    );
    let mut analysis =
        radix::module::driver::analyze_source(&session, "fixture.fab", source, Default::default())
            .unwrap();
    analysis.types.rational();
    let document = radix::services::encode_portable_hir_package_document(
        "fixture.fab",
        &analysis,
        &radix::module::driver::Config::default().with_dev_locale_root(),
        false,
    )
    .unwrap();
    let prepare = |_: Tier, _: &TierInput<'_>| Ok(document.clone());
    let dir = tempfile::tempdir().unwrap();
    let tiers = schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#);
    let error = run_mock_emit(
        dir.path(),
        "rationaltest",
        &caps_json("rationaltest", &tiers, ""),
        &prepare,
        None,
    )
    .unwrap_err();
    assert!(error.contains("rational"), "{error}");
    assert!(!dir.path().join("received.fab").exists());
    assert!(!dir.path().join("out.txt").exists());
    run_mock_emit(
        dir.path(),
        "rationaltest",
        &caps_json("rationaltest", &tiers, r#", "supports_rational":true"#),
        &prepare,
        None,
    )
    .unwrap();
    assert!(dir.path().join("received.fab").exists());
}

#[cfg(unix)]
#[test]
fn racket_discovery_requires_both_validated_tiers_and_supports_aliases() {
    let descriptor = serde_json::json!({
        "protocol_version":1,"target":"sexp","output_extension":"rkt",
        "supports_build":true,"supports_package":true,
        "input_tiers":["hir","mir"],
        "schema_versions":{"hir":HIR_SCHEMA,"mir":PACKAGE_MIR_SCHEMA}
    });
    let dir = tempfile::tempdir().unwrap();
    install_mock_plugin(dir.path(), "sexp", &descriptor.to_string());
    for alias in ["sexp", "lisp", "rkt", "racket"] {
        assert!(!is_builtin_target(alias));
        assert_eq!(
            discover_in(alias, &[dir.path().to_owned()]).unwrap(),
            dir.path().join("faber-emit-sexp")
        );
    }
    let caps: Capabilities = serde_json::from_value(descriptor).unwrap();
    caps.validate().unwrap();
    let mut program_only = caps.clone();
    program_only
        .input_tiers
        .iter_mut()
        .find(|tier| tier.tier == Tier::Mir)
        .unwrap()
        .schema_version = MIR_SCHEMA;
    assert!(program_only.validate().is_err());
    let mut missing_cli = caps;
    missing_cli
        .input_tiers
        .retain(|tier| tier.tier != Tier::Hir);
    assert!(missing_cli.validate().is_err());
}

#[test]
fn old_rust_hir_schema_refuses_with_upgrade_guidance() {
    let outdated: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"rust","input_tiers":[{"tier":"hir","schema_version":158}]}"#,
    )
    .expect("parse outdated rust capabilities");
    let err = outdated
        .validate()
        .expect_err("HIR 158 must be refused against current HIR schema");
    assert!(
        err.contains(&format!(
            "plugin expects hir schema version 158, this faber emits {HIR_SCHEMA}"
        )),
        "{err}"
    );
    assert!(err.contains("upgrade `faber-emit-rust`"), "{err}");
    assert!(err.contains(&format!("HIR schema {HIR_SCHEMA}")), "{err}");
    assert!(
        err.contains("faber library update faber-emit-rust"),
        "{err}"
    );

    let newer: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"rust","input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    ))
    .expect("parse newer rust capabilities");
    let newer_err = newer
        .validate()
        .expect_err("newer HIR schema must be refused");
    assert!(
        !newer_err.contains("upgrade `faber-emit-rust`"),
        "{newer_err}"
    );

    let matching: Capabilities = serde_json::from_str(&schema_fixture(
        r#"{"protocol_version":1,"target":"rust","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    ))
    .expect("parse matching rust capabilities");
    matching
        .validate()
        .expect("matching HIR schema must be accepted");
}

#[cfg(unix)]
#[path = "emitter_plugin_rational_test.rs"]
mod rational_tests;

#[test]
fn unsupported_emission_requires_a_single_target_bound_refusal() {
    let record = r#"{"kind":"refusal","target":"sample","category":"not_yet","issue":"sample_unsupported","message":"unsupported operand","file":"demo.fab"}"#;
    let classify = |text: &str| unsupported_emission("sample", Some(2), b"", text.as_bytes());
    let diagnostic = classify(record).expect("recognized emitter refusal");
    assert_eq!(diagnostic.code, Some("E1765"));
    assert_eq!(diagnostic.file, "demo.fab");
    let failure = Failure::unsupported(&diagnostic);
    assert_eq!(failure.status, faber_cli::exit_status::DATA_ERROR);
    assert!(failure.rendered);
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "sample")
    );
    for invalid in [
        record.replace("sample_unsupported", "unknown"),
        record.replace("not_yet", "unsupported"),
        record.replace("refusal", "progress"),
        record.replace("unsupported operand", " "),
        format!("{record}\n{record}"),
        format!("{record}\nunrelated error"),
    ] {
        assert!(classify(&invalid).is_none(), "{invalid}");
    }
    assert!(unsupported_emission("other", Some(2), b"", record.as_bytes()).is_none());
    assert!(unsupported_emission("sample", Some(2), b"partial", record.as_bytes()).is_none());
    for code in [None, Some(0), Some(1), Some(70)] {
        assert!(unsupported_emission("sample", code, b"", record.as_bytes()).is_none());
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn wasm_browser_package_build_publishes_glue_and_refuses_unknown_import() {
    let dir = tempfile::tempdir().unwrap();
    let package = dir.path().join("pkg");
    let out = dir.path().join("out");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(
        package.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
    )
    .unwrap();
    let manifest = |setting: &str| {
        format!(
            "[package]\nname = \"demo\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n{setting}\n"
        )
    };
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"wasm","output_extension":"wasm","supports_package":true,"supports_build":true,"distinct_build_verb":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    std::fs::write(dir.path().join("caps.json"), descriptor).unwrap();
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cat \"$HOME/module.wasm\"; fi\n",
    );
    std::fs::write(dir.path().join("module.wasm"), b"\0asm\x01\0\0\0").unwrap();
    with_mock_env(dir.path(), &dir.path().join("received"), None, |_| {
        for setting in ["", "[target.wasm]\nbrowser = false"] {
            std::fs::write(package.join("faber.toml"), manifest(setting)).unwrap();
            let artifact = external_build(
                "wasm",
                package.to_str().unwrap(),
                &out,
                true,
                None,
                false,
                None,
            )
            .unwrap();
            assert_eq!(artifact, out.join("pkg.wasm"));
            assert!(!out.join("browser.mjs").exists());
        }
        for spelling in ["wasm", "wasm-text"] {
            std::fs::write(
                package.join("faber.toml"),
                manifest(&format!("[target.{spelling}]\nbrowser = true")),
            )
            .unwrap();
            let artifact = external_build(
                "wasm",
                package.to_str().unwrap(),
                &out,
                true,
                None,
                false,
                None,
            )
            .unwrap();
            assert_eq!(artifact, out.join("browser.mjs"));
            assert!(
                std::fs::read_to_string(&artifact)
                    .unwrap()
                    .contains("pkg.wasm")
            );
        }
        let previous = std::fs::read(out.join("browser.mjs")).unwrap();
        // (module (import "bad" "x" (func)))
        std::fs::write(
            dir.path().join("module.wasm"),
            b"\0asm\x01\0\0\0\x01\x04\x01\x60\x00\x00\x02\x09\x01\x03bad\x01x\x00\x00",
        )
        .unwrap();
        let error = external_build(
            "wasm",
            package.to_str().unwrap(),
            &out,
            true,
            None,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(error.status, faber_cli::exit_status::DATA_ERROR);
        assert!(error.rendered);
        assert_eq!(std::fs::read(out.join("browser.mjs")).unwrap(), previous);
    });
}

#[cfg(unix)]
#[test]
fn missing_required_features_refuse_before_prepare_or_plugin_stdin() {
    use std::cell::Cell;

    let dir = tempfile::tempdir().unwrap();
    let descriptor = schema_fixture(&caps_json(
        "featmock",
        r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE,"formats":[1],"features":["partial-output-v1"]}"#,
        "",
    ));
    install_mock_plugin(dir.path(), "featmock", &descriptor);
    let received = dir.path().join("received.fab");
    let output = dir.path().join("out.txt");

    // 1. Missing required features fail BEFORE calling prepare or launching the plugin binary.
    let prepare_calls = Cell::new(0usize);
    let prepare = |tier: Tier, request: &TierInput<'_>| {
        prepare_calls.set(prepare_calls.get() + 1);
        canned_prepare(tier, request)
    };
    let missing_reqs = [
        RequiredFeature::new("targeted-break-v1").with_location(
            Some("src/calc.fab"),
            Some(radix::diagnostics::Span::new(30, 42)),
        ),
        RequiredFeature::new("rational-v1").with_location(
            Some("src/calc.fab"),
            Some(radix::diagnostics::Span::new(10, 19)),
        ),
    ];
    let (result, counts) = phase_counts::capture("emit", "featmock", || {
        with_mock_env(dir.path(), &received, None, |stdin| {
            emit_with_requirements(
                "featmock",
                "input.fab",
                stdin,
                Some(&output),
                &[(Tier::Hir, &missing_reqs)],
                &prepare,
            )
        })
    });
    let err = result.unwrap_err();
    assert_eq!(err.status, faber_cli::exit_status::DATA_ERROR);
    assert!(err.rendered);
    let rendered = err.to_string();
    assert!(
        rendered.contains("rational-v1") && rendered.contains("targeted-break-v1"),
        "{rendered}"
    );
    assert_eq!(
        prepare_calls.get(),
        0,
        "prepare must not run on missing features"
    );
    assert_eq!(counts.plugin.launches, 0, "plugin emit must not launch");
    assert!(!received.exists(), "plugin stdin must never be opened");
    assert!(!output.exists(), "output artifact must not be created");

    // 2. Empty requires passes and opens plugin stdin normally.
    let (empty_ok, empty_counts) = phase_counts::capture("emit", "featmock", || {
        with_mock_env(dir.path(), &received, None, |stdin| {
            emit_with_requirements("featmock", "input.fab", stdin, Some(&output), &[], &prepare)
        })
    });
    empty_ok.expect("empty requires must pass");
    assert_eq!(prepare_calls.get(), 1);
    assert_eq!(empty_counts.plugin.launches, 1);
    assert!(received.exists());

    // 3. Supported requires passes and opens plugin stdin normally.
    std::fs::remove_file(&received).unwrap();
    let supported_reqs = [RequiredFeature::new("partial-output-v1")];
    let (ok_res, ok_counts) = phase_counts::capture("emit", "featmock", || {
        with_mock_env(dir.path(), &received, None, |stdin| {
            emit_with_requirements(
                "featmock",
                "input.fab",
                stdin,
                Some(&output),
                &[(Tier::Hir, &supported_reqs)],
                &prepare,
            )
        })
    });
    ok_res.expect("supported requires must pass");
    assert_eq!(prepare_calls.get(), 2);
    assert_eq!(ok_counts.plugin.launches, 1);
    assert!(received.exists());
}

#[cfg(unix)]
#[test]
fn transitional_mir_multi_version_negotiates_highest_mutual_schema() {
    use std::cell::Cell;

    let dir = tempfile::tempdir().unwrap();
    let descriptor = schema_fixture(&caps_json(
        "mirmulti",
        r#"{"tier":"mir","schema_versions":[MIR_SCHEMA_FIXTURE,PACKAGE_MIR_SCHEMA_FIXTURE]}"#,
        r#","supports_rational":true"#,
    ));
    let saw_arena = Cell::new(false);
    let prepare = |tier: Tier, request: &TierInput<'_>| {
        assert_eq!(tier, Tier::Mir);
        saw_arena.set(request.mir_arena);
        canned_prepare(tier, request)
    };
    let received = run_mock_emit(dir.path(), "mirmulti", &descriptor, &prepare, None)
        .expect("multi-version MIR descriptor negotiates");
    assert!(
        saw_arena.get(),
        "should negotiate schema 4 (arena) over schema 2"
    );
    assert!(received.contains("+++ sexp mir"));
}

#[cfg(feature = "lir")]
#[test]
fn wasm32_linked_sermo_preserves_uncalled_answers() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("faber.toml"), "[package]\nname = \"events\"\nedition = \"balbus\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n[routes]\ndemo = \"@example/events\"\n").unwrap();
    std::fs::write(
        dir.path().join("main.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "./kit"
answer 'demo:echo' (string payload) → string { return payload }
main {}
"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("kit.fab"),
        r#"+++ toml
locale = "en"
+++ faber
answer 'demo:hello' (string payload) → string { return "Hello " + payload }
"#,
    )
    .unwrap();
    let p = super::super::emit_lir::prepare_sealed_lir_program(
        dir.path().to_str().unwrap(),
        None,
        None,
        Some("en"),
        true,
        true,
    )
    .unwrap();
    radix_lir::validate(&p).unwrap();
    for key in ["main", "__faber_answer"] {
        assert!(p.entries.iter().any(|e| e.name == key), "{key}");
    }
    for name in [
        "demo:hello",
        "@example/events:hello",
        "demo:echo",
        "@example/events:echo",
    ] {
        assert!(p.data.iter().any(|d| d.bytes == name.as_bytes()), "{name}");
    }
}

#[cfg(feature = "lir")]
#[test]
fn wasm32_sermo_stdin_retains_locale_and_rejects_export_collision() {
    let prepare = |source: &str| {
        super::super::emit_lir::prepare_sealed_lir_program(
            "-",
            Some(source.as_bytes()),
            None,
            None,
            true,
            true,
        )
    };
    let latin = r#"+++ toml
locale = "la"
[routes]
demo = "@example/events"
+++ faber
@ ad 'demo:echo'
functio echo(textus nomen) → textus { redde nomen }
incipit {}
"#;
    let p = prepare(latin).unwrap();
    assert!(p.data.iter().any(|d| d.bytes == b"verum"));
    assert!(p.entries.iter().any(|e| e.name == "__faber_answer"));
    let collision = r#"+++ toml
locale = "en"
[routes]
demo = "@example/events"
+++ faber
@ public
fn __faber_answer() → void {}
answer 'demo:echo' (string payload) → string { return payload }
"#;
    let err = prepare(collision).unwrap_err();
    assert!(err.contains("wasm32-answer-symbol-conflict"), "{err}");
}

#[cfg(unix)]
fn llvm_caps_descriptor() -> String {
    schema_fixture(
        r#"{"protocol_version":1,"target":"llvm","description":"mock llvm emitter","output_extension":"ll","supports_package":true,"supports_rational":false,"supports_build":false,"supports_run":false,"input_tiers":[{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE,"formats":[1]}]}"#,
    )
}

#[cfg(unix)]
fn install_arg_recording_mock_plugin(dir: &Path, name: &str, descriptor: &str, script: &str) {
    std::fs::write(dir.join("caps.json"), descriptor).expect("write mock descriptor");
    write_executable(dir, &format!("faber-emit-{name}"), script);
}

#[cfg(unix)]
fn with_mock_env_and_llvm_home<R>(
    dir: &Path,
    received: &Path,
    llvm_home: Option<&str>,
    body: impl FnOnce() -> R,
) -> R {
    let guard = ENV_LOCK.lock().unwrap();
    let previous_path = std::env::var_os("PATH");
    let previous_home = std::env::var_os("HOME");
    let previous_llvm_home = std::env::var_os("LLVM_HOME");
    let dirs = [dir, Path::new("/usr/bin"), Path::new("/bin")];
    unsafe { std::env::set_var("HOME", dir) };
    unsafe { std::env::set_var("PATH", std::env::join_paths(dirs).unwrap()) };
    unsafe { std::env::set_var("MOCK_CAPS", dir.join("caps.json")) };
    unsafe { std::env::set_var("MOCK_RECEIVED", received) };
    unsafe { std::env::set_var("MOCK_ARGS", dir.join("args.txt")) };
    unsafe { std::env::remove_var("MOCK_REFUSE") };
    match llvm_home {
        Some(value) => unsafe { std::env::set_var("LLVM_HOME", value) },
        None => unsafe { std::env::remove_var("LLVM_HOME") },
    }
    let result = body();
    match previous_path {
        Some(value) => unsafe { std::env::set_var("PATH", value) },
        None => unsafe { std::env::remove_var("PATH") },
    }
    match previous_home {
        Some(value) => unsafe { std::env::set_var("HOME", value) },
        None => unsafe { std::env::remove_var("HOME") },
    }
    match previous_llvm_home {
        Some(value) => unsafe { std::env::set_var("LLVM_HOME", value) },
        None => unsafe { std::env::remove_var("LLVM_HOME") },
    }
    unsafe { std::env::remove_var("MOCK_CAPS") };
    unsafe { std::env::remove_var("MOCK_RECEIVED") };
    unsafe { std::env::remove_var("MOCK_ARGS") };
    drop(guard);
    result
}

#[cfg(unix)]
fn read_recorded_args(dir: &Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("args.txt"))
        .expect("recorded mock args")
        .lines()
        .map(str::to_owned)
        .collect()
}

#[cfg(unix)]
fn mock_arg_recorder_script(stdout_body: &str) -> String {
    format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat \"$MOCK_CAPS\"\n    ;;\n  emit)\n    printf '%s\\n' \"$@\" > \"$MOCK_ARGS\"\n    cat > \"$MOCK_RECEIVED\"\n    {stdout_body}\n    ;;\n  *)\n    echo \"unknown verb: $1\" >&2\n    exit 2\n    ;;\nesac\n"
    )
}

#[cfg(unix)]
fn canned_canonical_lir_prepare(tier: Tier, request: &TierInput<'_>) -> Result<String, Failure> {
    assert_eq!(tier, Tier::Lir);
    assert!(request.lir_canonical, "expected canonical format 1 request");
    Ok("+++ toml\n[package]\nname = \"x\"\n\n+++ sexp lir\n(lir (format 1) (requires ()) (name \"x\"))\n".to_owned())
}

#[cfg(unix)]
fn host_valid_object_bytes() -> (String, Vec<u8>) {
    let triple = faber_cli::package::host_llvm_target_triple().expect("supported host triple");
    let bytes = match triple.as_str() {
        "aarch64-apple-darwin" => {
            let mut b = vec![0u8; 32];
            b[0..4].copy_from_slice(&0xfeed_facf_u32.to_le_bytes());
            b[4..8].copy_from_slice(&0x0100_000c_u32.to_le_bytes());
            b[12..16].copy_from_slice(&1_u32.to_le_bytes());
            b
        }
        "x86_64-unknown-linux-gnu" => {
            let mut b = vec![0u8; 64];
            b[0..4].copy_from_slice(b"\x7fELF");
            b[4] = 2;
            b[5] = 1;
            b[16..18].copy_from_slice(&1_u16.to_le_bytes());
            b[18..20].copy_from_slice(&62_u16.to_le_bytes());
            b
        }
        "aarch64-unknown-linux-gnu" => {
            let mut b = vec![0u8; 64];
            b[0..4].copy_from_slice(b"\x7fELF");
            b[4] = 2;
            b[5] = 1;
            b[16..18].copy_from_slice(&1_u16.to_le_bytes());
            b[18..20].copy_from_slice(&183_u16.to_le_bytes());
            b
        }
        other => panic!("unexpected unix test host triple: {other}"),
    };
    (triple, bytes)
}

#[cfg(unix)]
fn llvm_emit_request<'a>(
    target: &'a str,
    input: &'a str,
    output: Option<&'a Path>,
    build_dir: Option<&'a Path>,
    asm: bool,
    release: bool,
    locale: Option<&'a str>,
) -> EmitRequest<'a> {
    EmitRequest {
        target,
        input,
        stdin: None,
        output,
        build_dir,
        cache: false,
        package: false,
        emit_library: false,
        asm,
        library_home: None,
        rational: None,
        preflight_package: None,
        deferred_preflight: None,
        cache_mode: None,
        program_requires: &[],
        with_tests: false,
        locale,
        release,
        sealed_ir_eligible: false,
        destination: if build_dir.is_some() {
            OutputDestination::BundleDir
        } else if output.is_some() {
            OutputDestination::SingleFile
        } else {
            OutputDestination::Stdout
        },
    }
}

#[cfg(unix)]
#[test]
fn llvm_capabilities_negotiates_textual_ll_default() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.lir");
    let output = dir.path().join("out.ll");
    install_arg_recording_mock_plugin(
        dir.path(),
        "llvm",
        &llvm_caps_descriptor(),
        &mock_arg_recorder_script("printf '; llvm ir\\n'"),
    );
    with_mock_env_and_llvm_home(dir.path(), &received, None, || {
        emit_with_artifact(
            llvm_emit_request("llvm", "input.fab", Some(&output), None, false, false, None),
            |tier| tier == Tier::Lir,
            &canned_canonical_lir_prepare,
            false,
        )
        .expect("emit -t llvm succeeds");
    });
    let doc = std::fs::read_to_string(&received).unwrap();
    assert!(doc.contains("(format 1)"), "{doc}");
    assert!(doc.contains("(requires ())"), "{doc}");
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "; llvm ir\n");
}

#[cfg(unix)]
#[test]
fn llvm_emit_asm_forwards_emit_equals_asm() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.lir");
    let output = dir.path().join("out.s");
    install_arg_recording_mock_plugin(
        dir.path(),
        "llvm",
        &llvm_caps_descriptor(),
        &mock_arg_recorder_script("printf '.text\\n'"),
    );
    with_mock_env_and_llvm_home(dir.path(), &received, None, || {
        emit_with_artifact(
            llvm_emit_request("llvm", "input.fab", Some(&output), None, true, false, None),
            |tier| tier == Tier::Lir,
            &canned_canonical_lir_prepare,
            false,
        )
        .expect("emit -t llvm --asm succeeds");
    });
    let llvm_args = read_recorded_args(dir.path());
    assert!(
        llvm_args.contains(&"--emit=asm".to_owned()),
        "{llvm_args:?}"
    );
    assert!(!llvm_args.contains(&"--asm".to_owned()), "{llvm_args:?}");

    // Confirm isa still receives bare `--asm`.
    let isa_caps = schema_fixture(
        r#"{"protocol_version":1,"target":"isa","description":"mock isa","output_extension":"o","supports_package":true,"supports_rational":false,"supports_build":false,"supports_run":false,"input_tiers":[{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE,"formats":[1]}]}"#,
    );
    install_arg_recording_mock_plugin(
        dir.path(),
        "isa",
        &isa_caps,
        &mock_arg_recorder_script("printf '.text\\n'"),
    );
    with_mock_env_and_llvm_home(dir.path(), &received, None, || {
        emit_with_artifact(
            llvm_emit_request("isa", "input.fab", Some(&output), None, true, false, None),
            |tier| tier == Tier::Lir,
            &canned_canonical_lir_prepare,
            false,
        )
        .expect("emit -t isa --asm succeeds");
    });
    let isa_args = read_recorded_args(dir.path());
    assert!(isa_args.contains(&"--asm".to_owned()), "{isa_args:?}");
    assert!(!isa_args.contains(&"--emit=asm".to_owned()), "{isa_args:?}");
}

#[cfg(unix)]
#[test]
fn llvm_build_forwards_emit_o_arch_opt_and_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let received = dir.path().join("received.lir");
    let (host_triple, obj_bytes) = host_valid_object_bytes();
    let obj_path = dir.path().join("mock.o");
    std::fs::write(&obj_path, &obj_bytes).unwrap();
    install_arg_recording_mock_plugin(
        dir.path(),
        "llvm",
        &llvm_caps_descriptor(),
        &mock_arg_recorder_script(&format!("cat '{}'", obj_path.display())),
    );
    for (release, expected_opt) in [(false, "none"), (true, "O2")] {
        with_mock_env_and_llvm_home(dir.path(), &received, None, || {
            let _ = emit_with_artifact(
                llvm_emit_request(
                    "llvm",
                    "input.fab",
                    None,
                    Some(&out_dir),
                    false,
                    release,
                    None,
                ),
                |tier| tier == Tier::Lir,
                &canned_canonical_lir_prepare,
                false,
            );
        });
        let args = read_recorded_args(dir.path());
        assert!(args.contains(&"--emit=o".to_owned()), "{args:?}");
        assert!(
            args.windows(2)
                .any(|w| w[0] == "--arch" && w[1] == host_triple),
            "{args:?}"
        );
        assert!(
            args.windows(2)
                .any(|w| w[0] == "--opt" && w[1] == expected_opt),
            "{args:?}"
        );
        assert!(args.contains(&"--token-true=true".to_owned()), "{args:?}");
        assert!(args.contains(&"--token-false=false".to_owned()), "{args:?}");
        assert!(args.contains(&"--token-none=none".to_owned()), "{args:?}");
        assert!(args.contains(&"--token-tuple=tuple".to_owned()), "{args:?}");
        assert!(
            !out_dir.join("input.ll").exists(),
            "build must not append .ll to executable output"
        );
    }
}

#[cfg(unix)]
#[test]
fn llvm_build_non_english_locale_forwards_localized_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let input_path = dir.path().join("prog.fab");
    std::fs::write(
        &input_path,
        "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {}\n",
    )
    .unwrap();
    let received = dir.path().join("received.lir");
    let (_, obj_bytes) = host_valid_object_bytes();
    let obj_path = dir.path().join("mock.o");
    std::fs::write(&obj_path, &obj_bytes).unwrap();
    install_arg_recording_mock_plugin(
        dir.path(),
        "llvm",
        &llvm_caps_descriptor(),
        &mock_arg_recorder_script(&format!("cat '{}'", obj_path.display())),
    );
    let input_str = input_path.to_str().unwrap();
    with_mock_env_and_llvm_home(dir.path(), &received, None, || {
        let _ = emit_with_artifact(
            llvm_emit_request("llvm", input_str, None, Some(&out_dir), false, false, None),
            |tier| tier == Tier::Lir,
            &canned_canonical_lir_prepare,
            false,
        );
    });
    let args = read_recorded_args(dir.path());
    assert!(args.contains(&"--token-true=verum".to_owned()), "{args:?}");
    assert!(
        args.contains(&"--token-false=falsum".to_owned()),
        "{args:?}"
    );
    assert!(args.contains(&"--token-none=nihil".to_owned()), "{args:?}");
    assert!(
        args.contains(&"--token-tuple=iuncta".to_owned()),
        "{args:?}"
    );
}

#[cfg(unix)]
#[test]
fn llvm_build_target_manifest_forwards_opt_and_respects_llvm_home_precedence() {
    let dir = tempfile::tempdir().unwrap();
    let pkg_dir = dir.path().join("pkg");
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(pkg_dir.join("src")).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(pkg_dir.join("src/main.fab"), "main {}\n").unwrap();
    std::fs::write(
        pkg_dir.join("faber.toml"),
        "[package]\nname = \"demo\"\n[paths]\nentry = \"main.fab\"\n[target.llvm]\nopt = \"O3\"\nllvm_dir = \"/custom/llvm/bin\"\nclang = \"/custom/clang\"\n",
    )
    .unwrap();
    let input_path = pkg_dir.join("src/main.fab");
    let input_str = input_path.to_str().unwrap();
    let received = dir.path().join("received.lir");
    let (_, obj_bytes) = host_valid_object_bytes();
    let obj_path = dir.path().join("mock.o");
    std::fs::write(&obj_path, &obj_bytes).unwrap();
    install_arg_recording_mock_plugin(
        dir.path(),
        "llvm",
        &llvm_caps_descriptor(),
        &mock_arg_recorder_script(&format!("cat '{}'", obj_path.display())),
    );

    // LLVM_HOME unset: forward manifest opt, llvm_dir, and clang.
    with_mock_env_and_llvm_home(dir.path(), &received, None, || {
        let _ = emit_with_artifact(
            llvm_emit_request("llvm", input_str, None, Some(&out_dir), false, false, None),
            |tier| tier == Tier::Lir,
            &canned_canonical_lir_prepare,
            false,
        );
    });
    let args = read_recorded_args(dir.path());
    assert!(
        args.windows(2).any(|w| w[0] == "--opt" && w[1] == "O3"),
        "{args:?}"
    );
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--llvm-dir" && w[1] == "/custom/llvm/bin"),
        "{args:?}"
    );
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--clang" && w[1] == "/custom/clang"),
        "{args:?}"
    );

    // LLVM_HOME set (including empty ""): suppress manifest llvm_dir and clang.
    for llvm_home in ["/env/llvm", ""] {
        with_mock_env_and_llvm_home(dir.path(), &received, Some(llvm_home), || {
            let _ = emit_with_artifact(
                llvm_emit_request("llvm", input_str, None, Some(&out_dir), false, false, None),
                |tier| tier == Tier::Lir,
                &canned_canonical_lir_prepare,
                false,
            );
        });
        let args = read_recorded_args(dir.path());
        assert!(
            args.windows(2).any(|w| w[0] == "--opt" && w[1] == "O3"),
            "{args:?}"
        );
        assert!(!args.contains(&"--llvm-dir".to_owned()), "{args:?}");
        assert!(!args.contains(&"--clang".to_owned()), "{args:?}");
    }

    // --release overrides manifest opt = "O3" to "O2".
    with_mock_env_and_llvm_home(dir.path(), &received, None, || {
        let _ = emit_with_artifact(
            llvm_emit_request("llvm", input_str, None, Some(&out_dir), false, true, None),
            |tier| tier == Tier::Lir,
            &canned_canonical_lir_prepare,
            false,
        );
    });
    let args = read_recorded_args(dir.path());
    assert!(
        args.windows(2).any(|w| w[0] == "--opt" && w[1] == "O2"),
        "{args:?}"
    );
}

#[cfg(all(unix, feature = "mir-clif", feature = "lir"))]
#[test]
fn llvm_build_missing_entry_uses_no_entry_trampoline() {
    let no_entry_source =
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nfn helper() → i32 { return 7 }\n";
    let with_entry_source = "+++ toml\nlocale = \"en\"\n+++ faber\nmain {}\n";
    let no_entry_prog = super::super::emit_lir::prepare_sealed_lir_program(
        "-",
        Some(no_entry_source.as_bytes()),
        None,
        None,
        false,
        true,
    )
    .expect("prepare entryless lir");
    let with_entry_prog = super::super::emit_lir::prepare_sealed_lir_program(
        "-",
        Some(with_entry_source.as_bytes()),
        None,
        None,
        false,
        true,
    )
    .expect("prepare entry lir");
    let no_entry_doc = format!(
        "+++ toml\n[package]\nname = \"x\"\n\n+++ sexp lir\n{}\n",
        radix_lir::sexp::encode_canonical(&no_entry_prog).to_string_compact()
    );
    let with_entry_doc = format!(
        "+++ toml\n[package]\nname = \"x\"\n\n+++ sexp lir\n{}\n",
        radix_lir::sexp::encode_canonical(&with_entry_prog).to_string_compact()
    );
    assert!(!document_has_main_entry(&no_entry_doc));
    assert!(document_has_main_entry(&with_entry_doc));
}

#[cfg(unix)]
#[test]
fn llvm_missing_plugin_fails_closed_without_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let guard = ENV_LOCK.lock().unwrap();
    let previous_path = std::env::var_os("PATH");
    let previous_home = std::env::var_os("HOME");
    unsafe { std::env::set_var("HOME", dir.path()) };
    unsafe { std::env::set_var("PATH", "") };
    let emit_err = emit_with_artifact(
        llvm_emit_request("llvm", "input.fab", None, None, false, false, None),
        |tier| tier == Tier::Lir,
        &canned_canonical_lir_prepare,
        false,
    )
    .err()
    .expect("missing plugin must fail emit");
    let build_err = emit_with_artifact(
        llvm_emit_request(
            "llvm",
            "input.fab",
            None,
            Some(&out_dir),
            false,
            false,
            None,
        ),
        |tier| tier == Tier::Lir,
        &canned_canonical_lir_prepare,
        false,
    )
    .err()
    .expect("missing plugin must fail build");
    match previous_path {
        Some(value) => unsafe { std::env::set_var("PATH", value) },
        None => unsafe { std::env::remove_var("PATH") },
    }
    match previous_home {
        Some(value) => unsafe { std::env::set_var("HOME", value) },
        None => unsafe { std::env::remove_var("HOME") },
    }
    drop(guard);
    assert_eq!(emit_err.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(emit_err.contains("faber-emit-llvm"), "{emit_err}");
    assert_eq!(build_err.status, faber_cli::exit_status::UNAVAILABLE);
    assert!(build_err.contains("faber-emit-llvm"), "{build_err}");
}

#[cfg(unix)]
#[test]
fn llvm_refusal_json_propagates_exit_code_and_message() {
    let dir = tempfile::tempdir().unwrap();
    let received = dir.path().join("received.lir");
    let output = dir.path().join("out.s");
    for (exit_code, category, issue_name, expected_status) in [
        (
            69,
            "target",
            "llvm_toolchain_missing",
            faber_cli::exit_status::UNAVAILABLE,
        ),
        (
            2,
            "not_yet",
            "llvm_unsupported",
            faber_cli::exit_status::DATA_ERROR,
        ),
        (
            2,
            "target",
            "llvm_narrow_ptr_unsupported",
            faber_cli::exit_status::SOFTWARE,
        ),
    ] {
        let json = format!(
            r#"{{"kind":"target_refusal","category":"{category}","target":"llvm","issue":"{issue_name}","shape":"llvm","message":"refused: {issue_name}"}}"#
        );
        let script = format!(
            "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat \"$MOCK_CAPS\"\n    ;;\n  emit)\n    cat > \"$MOCK_RECEIVED\"\n    printf '%s\\n' '{json}' >&2\n    exit {exit_code}\n    ;;\nesac\n"
        );
        install_arg_recording_mock_plugin(dir.path(), "llvm", &llvm_caps_descriptor(), &script);
        let err = with_mock_env_and_llvm_home(dir.path(), &received, None, || {
            emit_with_artifact(
                llvm_emit_request("llvm", "input.fab", Some(&output), None, true, false, None),
                |tier| tier == Tier::Lir,
                &canned_canonical_lir_prepare,
                false,
            )
            .err()
            .expect("plugin refusal must fail closed")
        });
        assert_eq!(err.status, expected_status, "{issue_name}: {err:?}");
        assert!(!output.exists(), "refused emit must not write output file");
    }
}

#[cfg(unix)]
#[test]
fn llvm_build_rejects_corrupt_or_wrong_arch_object_before_linking() {
    let dir = tempfile::tempdir().unwrap();
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let received = dir.path().join("received.lir");
    let (host_triple, _) = host_valid_object_bytes();
    let wrong_obj = if host_triple == "aarch64-apple-darwin" {
        let mut b = vec![0u8; 64];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[16..18].copy_from_slice(&1_u16.to_le_bytes());
        b[18..20].copy_from_slice(&62_u16.to_le_bytes());
        b
    } else {
        let mut b = vec![0u8; 32];
        b[0..4].copy_from_slice(&0xfeed_facf_u32.to_le_bytes());
        b[4..8].copy_from_slice(&0x0100_000c_u32.to_le_bytes());
        b[12..16].copy_from_slice(&1_u32.to_le_bytes());
        b
    };
    let wrong_path = dir.path().join("wrong.o");
    std::fs::write(&wrong_path, &wrong_obj).unwrap();
    for (label, body) in [
        ("corrupt", "printf 'not-an-object'".to_owned()),
        ("wrong-arch", format!("cat '{}'", wrong_path.display())),
    ] {
        install_arg_recording_mock_plugin(
            dir.path(),
            "llvm",
            &llvm_caps_descriptor(),
            &mock_arg_recorder_script(&body),
        );
        let err = with_mock_env_and_llvm_home(dir.path(), &received, None, || {
            emit_with_artifact(
                llvm_emit_request(
                    "llvm",
                    "input.fab",
                    None,
                    Some(&out_dir),
                    false,
                    false,
                    None,
                ),
                |tier| tier == Tier::Lir,
                &canned_canonical_lir_prepare,
                false,
            )
            .err()
            .expect(&format!("{label} object must fail before linking"))
        });
        assert!(
            err.message.contains("isa_object_arch_mismatch") || err.message.contains("expected "),
            "{label}: {err:?}"
        );
        assert!(
            !out_dir.join("input.o").exists(),
            "{label}: object must not be written before validation passes"
        );
    }
}

#[cfg(unix)]
#[test]
fn discover_all_deduplicates_registered_and_disk_emitters() {
    use faber_emitter_api::{EmitterError, EmitterPayload, EmitterRequest, InProcessEmitter};
    const CHILD: &str = "FABER_DISCOVER_ALL_PRECEDENCE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(CHILD, "1")
            .env_remove("FABER_TOOLCHAIN_DIR")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    struct Fixture;
    impl InProcessEmitter for Fixture {
        fn target(&self) -> &'static str {
            "discover-all-precedence-fixture"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            unreachable!()
        }
        fn execute(&self, _: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            unreachable!()
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let dev = dir.path().join(".faber/development-links");
    let disk = dir.path().join(".faber/emitters");
    let empty_path = dir.path().join("empty-path");
    let marker = dir.path().join("plugin-ran.marker");
    std::fs::create_dir_all(&dev).unwrap();
    std::fs::create_dir_all(&disk).unwrap();
    std::fs::create_dir_all(&empty_path).unwrap();
    let script = "#!/bin/sh\nprintf 'ran\\n' >> \"$FABER_TEST_MARKER\"\nexit 0\n";
    write_executable(&dev, "faber-emit-discover-all-precedence-fixture", script);
    write_executable(&disk, "faber-emit-discover-all-precedence-fixture", script);
    let ext_dev = write_executable(&dev, "faber-emit-discover-all-external-control", script);
    write_executable(&disk, "faber-emit-discover-all-external-control", script);
    // The child process isolates its environment and global registry from other tests.
    unsafe {
        std::env::set_var("HOME", dir.path());
        std::env::set_var("PATH", &empty_path);
        std::env::set_var("FABER_TEST_MARKER", &marker);
    }
    faber_emitter_api::register(&Fixture);
    let listed = discover_all();
    let matches: Vec<_> = listed
        .iter()
        .filter(|item| item.name == "discover-all-precedence-fixture")
        .collect();
    assert_eq!(matches.len(), 1);
    assert_eq!(
        matches[0].path,
        in_process_path("discover-all-precedence-fixture")
    );
    let ext_matches: Vec<_> = listed
        .iter()
        .filter(|item| item.name == "discover-all-external-control")
        .collect();
    assert_eq!(ext_matches.len(), 1);
    assert_eq!(ext_matches[0].path, ext_dev);
    assert!(!marker.exists());
}
