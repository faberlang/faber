//! Discovery, capabilities, bundling, refusal, and mock-plugin dispatch checks for external emitters.

use super::*;
use std::sync::Mutex;

fn schema_fixture(text: &str) -> String {
    text.replace("HIR_SCHEMA_FIXTURE", &HIR_SCHEMA.to_string())
        .replace(
            "PACKAGE_MIR_SCHEMA_FIXTURE",
            &PACKAGE_MIR_SCHEMA.to_string(),
        )
        .replace("MIR_SCHEMA_FIXTURE", &MIR_SCHEMA.to_string())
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

/// Canned `+++ sexp` documents for the tier a mock plugin requests.
fn canned_prepare(tier: Tier, _request: &TierInput<'_>) -> Result<String, Failure> {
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
        supports_package: false,
        supports_build: true,
        distinct_build_verb: false,
        library_output_extension: None,
        supports_run: false,
        input_tiers: vec![TierRequest {
            tier: Tier::Hir,
            schema_version: HIR_SCHEMA,
        }],
        host_float_widen: false,
        mir_options: None,
        kir_target: None,
        cache_section: None,
    };
    assert!(caps.validate().is_err());
    caps.protocol_version = PROTOCOL_MAJOR;
    caps.input_tiers.clear();
    assert!(caps.validate().is_err());
    caps.input_tiers = vec![TierRequest {
        tier: Tier::Mir,
        schema_version: 9,
    }];
    assert!(caps.validate().is_err());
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
        supports_package: false,
        supports_build: false,
        distinct_build_verb: false,
        library_output_extension: None,
        supports_run: false,
        input_tiers: vec![TierRequest {
            tier: Tier::Hir,
            schema_version: HIR_SCHEMA,
        }],
        host_float_widen: true,
        mir_options: None,
        kir_target: None,
        cache_section: None,
    };
    caps.check_profiles()
        .expect("host float widening is supported");
    caps.host_float_widen = false;
    caps.input_tiers = vec![TierRequest {
        tier: Tier::Mir,
        schema_version: MIR_SCHEMA,
    }];
    caps.mir_options = Some(MirOptions::Names(vec!["range_guard_i64_edges".to_owned()]));
    caps.check_profiles()
        .expect("default MIR edge guard is supported");
    caps.mir_options = Some(MirOptions::Names(vec![
        "range_guard_i64_edges".to_owned(),
        "unknown".to_owned(),
    ]));
    assert!(caps.check_profiles().unwrap_err().contains("unknown"));
    caps.mir_options = Some(MirOptions::Settings(
        [("range_guard_i64_edges".to_owned(), false)].into(),
    ));
    caps.check_profiles().unwrap();
    assert!(caps.omit_mir_edge_guard());
    caps.mir_options = Some(MirOptions::Settings([("unknown".to_owned(), false)].into()));
    assert!(caps.check_profiles().unwrap_err().contains("unknown"));
    caps.mir_options = None;
    caps.input_tiers = vec![TierRequest {
        tier: Tier::Kir,
        schema_version: 1,
    }];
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
    let kir = "+++ toml\n[package]\nname = \"x\"\n\n+++ sexp kir\n(kir)\n";
    let document =
        bundle(&[(Tier::Hir, hir.to_owned()), (Tier::Kir, kir.to_owned())]).expect("bundle");
    assert_eq!(document.matches("+++ toml").count(), 1);
    assert!(document.contains("+++ sexp hir\n(hir)"));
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
    assert!(is_builtin_target("rust"));
    assert!(is_builtin_target("wasm"));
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
    assert!(discover_in("missing", &dirs).is_err());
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
        "",
    );
    let document = run_mock_emit(dir.path(), "mockmir", &descriptor, &canned_prepare, None)
        .expect("external emit");
    assert!(document.contains("+++ sexp mir"), "{document}");
    assert!(!document.contains("+++ sexp hir"), "{document}");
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
        "",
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
        "",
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
            false,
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
    assert!(received.contains("(hir body)"), "{received}");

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
        r#"{"protocol_version":1,"target":"basic","description":"Pure-Faber Commodore 64 BASIC V2 emitter plugin","output_extension":"bas","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["hir","mir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE,"mir":MIR_SCHEMA_FIXTURE},"mir_options":{"range_guard_i64_edges":false}}"#,
    );
    let received = run_mock_emit(dir.path(), "basic", &descriptor, &canned_prepare, None)
        .expect("basic external emit should succeed");
    assert!(received.contains("+++ sexp hir"), "{received}");
    assert!(received.contains("(hir body)"), "{received}");
    assert!(received.contains("+++ sexp mir"), "{received}");
    assert!(received.contains("(mir body)"), "{received}");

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

    with_mock_env(dir.path(), &received, None, |_| {
        emit_cache_with("lean", source_path.to_str().unwrap(), &canned_prepare)
            .expect("lean --cache should splice lean model");
    });
    let expected_stamp = handroll::sha256_hex(b"main {}\n");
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

    // Second --cache refresh is byte-identical.
    with_mock_env(dir.path(), &received, None, |_| {
        emit_cache_with("lean", source_path.to_str().unwrap(), &canned_prepare)
            .expect("second lean --cache should be idempotent");
    });
    assert_eq!(std::fs::read_to_string(&source_path).unwrap(), after_first);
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

    // Plugin refusal leaves the file untouched.
    let refusal = r#"{"kind":"refusal","category":"unsupported","issue":"lean_unsupported","target":"lean2","shape":"async","message":"unsupported on target lean2: async"}"#;
    let err = with_mock_env(dir.path(), &received, Some(refusal), |_| {
        emit_cache_with("lean2", source_path.to_str().unwrap(), &canned_prepare).unwrap_err()
    });
    assert!(err.to_string().contains("plugin refusal"), "{err}");
    assert_eq!(std::fs::read_to_string(&source_path).unwrap(), original);
}

#[path = "emitter_package_test.rs"]
mod package_tests;
