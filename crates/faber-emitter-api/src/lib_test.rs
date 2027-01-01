use super::*;

struct MockEmitter;

impl InProcessEmitter for MockEmitter {
    fn target(&self) -> &'static str {
        "mock-test"
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(r#"{"protocol_version":1,"target":"mock-test"}"#.to_owned())
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match (request.verb, request.input) {
            (EmitterVerb::Emit, EmitterInput::Document(doc)) => {
                Ok(EmitterPayload::text(doc.to_owned()))
            }
            (EmitterVerb::Emit, EmitterInput::SealedIr(ir)) => {
                let value = ir
                    .downcast_ref::<u64>()
                    .ok_or_else(|| EmitterError::usage("mock-test", "expected u64 sealed IR"))?;
                Ok(EmitterPayload::text(format!("sealed:{value}")))
            }
            _ => Err(EmitterError::usage("mock-test", "unsupported request")),
        }
    }
}

static MOCK: MockEmitter = MockEmitter;

#[test]
fn register_lookup_and_execute_round_trip() {
    register(&MOCK);
    let emitter = get("mock-test").expect("registered mock emitter");
    assert!(registered_targets().contains(&"mock-test"));

    let caps = emitter.capabilities_json().expect("capabilities");
    assert!(caps.contains("\"mock-test\""));

    let out = emitter
        .execute(EmitterRequest::emit_document("hello in-process"))
        .expect("emit succeeds");
    assert_eq!(out.bytes, b"hello in-process");
    assert!(!out.executable);

    assert!(emitter.supports_sealed_ir());
    let sealed_value = 42u64;
    let sealed = emitter
        .execute(EmitterRequest::emit_sealed_ir(&sealed_value))
        .expect("sealed IR succeeds");
    assert_eq!(sealed.bytes, b"sealed:42");

    let err = emitter
        .execute(EmitterRequest::build_document(""))
        .expect_err("build refused");
    assert_eq!(err.status(), 64);
    let stderr = String::from_utf8(err.to_stderr_bytes()).expect("utf8 stderr");
    assert!(stderr.contains("\"kind\":\"refusal\""));
    assert!(stderr.contains("\"category\":\"usage\""));
}

#[test]
fn fab_document_emitter_helper_maps_ok_refusal_and_trap() {
    let ok = execute_fab_document_emitter(
        "demo",
        EmitterRequest::emit_document("doc"),
        |doc| (true, 0, format!("out:{doc}"), String::new()),
        |r| r,
    )
    .expect("ok");
    assert_eq!(ok.bytes, b"out:doc");

    let refused = execute_fab_document_emitter(
        "demo",
        EmitterRequest::emit_document("doc"),
        |_| (false, 2, String::new(), r#"{"kind":"refusal"}"#.to_owned()),
        |r| r,
    )
    .expect_err("refusal");
    assert_eq!(refused.status(), 2);
    assert_eq!(refused.to_stderr_bytes(), b"{\"kind\":\"refusal\"}\n");

    let trapped = execute_fab_document_emitter(
        "demo",
        EmitterRequest::emit_document("doc"),
        |_| -> (bool, i64, String, String) { panic!("boom") },
        |r| r,
    )
    .expect_err("trap");
    assert_eq!(trapped.status(), 1);
    assert!(
        String::from_utf8(trapped.to_stderr_bytes())
            .unwrap()
            .contains("internal demo emitter trap: boom")
    );
}

#[test]
fn fab_binary_document_emitter_helper_maps_ok_refusal_trap_and_usage() {
    let raw = vec![0x00, 0x61, 0x73, 0x6d, 0xff];
    let ok = execute_fab_binary_document_emitter(
        "evm",
        EmitterRequest::emit_document("doc"),
        |doc| {
            let mut out = raw.clone();
            out.extend_from_slice(doc.as_bytes());
            (true, 0, out, String::new())
        },
        |r| r,
    )
    .expect("ok");
    assert_eq!(ok.bytes, [0x00, 0x61, 0x73, 0x6d, 0xff, b'd', b'o', b'c']);
    assert!(!ok.executable);

    let refused = execute_fab_binary_document_emitter(
        "evm",
        EmitterRequest::emit_document("doc"),
        |_| (false, 2, Vec::new(), r#"{"kind":"refusal"}"#.to_owned()),
        |r| r,
    )
    .expect_err("refusal");
    assert_eq!(refused.status(), 2);
    assert_eq!(refused.to_stderr_bytes(), b"{\"kind\":\"refusal\"}\n");

    let trapped = execute_fab_binary_document_emitter(
        "evm",
        EmitterRequest::emit_document("doc"),
        |_| -> (bool, i64, Vec<u8>, String) { panic!("bad opcode") },
        |r| r,
    )
    .expect_err("trap");
    assert_eq!(trapped.status(), 1);
    assert!(
        String::from_utf8(trapped.to_stderr_bytes())
            .unwrap()
            .contains("internal evm emitter trap: bad opcode")
    );

    let wrong_verb = execute_fab_binary_document_emitter(
        "evm",
        EmitterRequest::build_document("doc"),
        |_| (true, 0, Vec::new(), String::new()),
        |r| r,
    )
    .expect_err("build rejected");
    assert_eq!(wrong_verb.status(), 64);

    let wrong_input = execute_fab_binary_document_emitter(
        "evm",
        EmitterRequest::emit_package_dir(Path::new("/tmp/pkg")),
        |_| (true, 0, Vec::new(), String::new()),
        |r| r,
    )
    .expect_err("package dir rejected");
    assert_eq!(wrong_input.status(), 64);
}

#[test]
fn fab_package_emitter_helper_supports_document_package_dir_verbs_and_options() {
    let allowed = &[EmitterVerb::Emit, EmitterVerb::Build];
    let pkg_dir = Path::new("/tmp/demo-pkg");

    let doc_out = execute_fab_package_emitter(
        "sexp",
        EmitterRequest::emit_document("(mir)").with_options(EmitterOptions {
            with_tests: true,
            ..EmitterOptions::default()
        }),
        allowed,
        |verb, input, opts| {
            let FabPackageInput::Document(doc) = input else {
                panic!("expected document");
            };
            (
                true,
                0,
                format!("{}:{}:{doc}", verb.as_str(), opts.with_tests),
                String::new(),
            )
        },
        |r| r,
    )
    .expect("document emit ok");
    assert_eq!(doc_out.bytes, b"emit:true:(mir)");

    let pkg_out = execute_fab_package_emitter(
        "sexp",
        EmitterRequest::build_package_dir(pkg_dir),
        allowed,
        |verb, input, opts| {
            let FabPackageInput::PackageDir(dir) = input else {
                panic!("expected package dir");
            };
            (
                true,
                0,
                format!("{}:{}:{}", verb.as_str(), opts.with_tests, dir.display()),
                String::new(),
            )
        },
        |r| r,
    )
    .expect("package dir build ok");
    assert_eq!(pkg_out.bytes, b"build:false:/tmp/demo-pkg");

    let refused = execute_fab_package_emitter(
        "sexp",
        EmitterRequest::emit_document("(mir)"),
        allowed,
        |_, _, _| (false, 65, String::new(), r#"{"kind":"refusal"}"#.to_owned()),
        |r| r,
    )
    .expect_err("refusal");
    assert_eq!(refused.status(), 65);
    assert_eq!(refused.to_stderr_bytes(), b"{\"kind\":\"refusal\"}\n");

    let trapped = execute_fab_package_emitter(
        "sexp",
        EmitterRequest::emit_document("(mir)"),
        allowed,
        |_, _, _| -> (bool, i64, String, String) { panic!("sexp boom") },
        |r| r,
    )
    .expect_err("trap");
    assert_eq!(trapped.status(), 1);
    assert!(
        String::from_utf8(trapped.to_stderr_bytes())
            .unwrap()
            .contains("internal sexp emitter trap: sexp boom")
    );

    let rejected_verb = execute_fab_package_emitter(
        "sexp",
        EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::Document("(mir)"),
            options: EmitterOptions::default(),
        },
        allowed,
        |_, _, _| (true, 0, String::new(), String::new()),
        |r| r,
    )
    .expect_err("build-files rejected");
    assert_eq!(rejected_verb.status(), 64);
    assert!(
        String::from_utf8(rejected_verb.to_stderr_bytes())
            .unwrap()
            .contains("supports only `emit`, `build`, not `build-files`")
    );

    let empty_verbs = execute_fab_package_emitter(
        "sexp",
        EmitterRequest::emit_document("(mir)"),
        &[],
        |_, _, _| (true, 0, String::new(), String::new()),
        |r| r,
    )
    .expect_err("empty allowed_verbs rejected");
    assert_eq!(empty_verbs.status(), 64);

    let sealed_value = 7u64;
    let rejected_input = execute_fab_package_emitter(
        "sexp",
        EmitterRequest::emit_sealed_ir(&sealed_value),
        allowed,
        |_, _, _| (true, 0, String::new(), String::new()),
        |r| r,
    )
    .expect_err("sealed IR rejected");
    assert_eq!(rejected_input.status(), 64);
}

#[test]
fn fab_binary_package_emitter_helper_supports_wasm_style_dispatch() {
    let allowed = &[EmitterVerb::Emit, EmitterVerb::Build];
    let pkg_dir = Path::new("/tmp/wasm-pkg");

    let doc_out = execute_fab_binary_package_emitter(
        "wasm",
        EmitterRequest::emit_document("(artifact)").with_options(EmitterOptions {
            library: true,
            ..EmitterOptions::default()
        }),
        allowed,
        |verb, input, opts| {
            assert_eq!(verb, EmitterVerb::Emit);
            assert_eq!(input, FabPackageInput::Document("(artifact)"));
            assert!(opts.library);
            (true, 0, vec![0x00, 0x61, 0x73, 0x6d], String::new())
        },
        |r| r,
    )
    .expect("wasm document ok");
    assert_eq!(doc_out.bytes, [0x00, 0x61, 0x73, 0x6d]);
    assert!(!doc_out.executable);

    let pkg_out = execute_fab_binary_package_emitter(
        "wasm",
        EmitterRequest::build_package_dir(pkg_dir),
        allowed,
        |verb, input, _opts| {
            assert_eq!(verb, EmitterVerb::Build);
            assert_eq!(input, FabPackageInput::PackageDir(pkg_dir));
            (true, 0, vec![0x01, 0x00, 0x00, 0x00], String::new())
        },
        |r| r,
    )
    .expect("wasm package ok");
    assert_eq!(pkg_out.bytes, [0x01, 0x00, 0x00, 0x00]);
    assert!(!pkg_out.executable);

    let refused = execute_fab_binary_package_emitter(
        "wasm",
        EmitterRequest::build_package_dir(pkg_dir),
        allowed,
        |_, _, _| {
            (
                false,
                2,
                Vec::new(),
                r#"{"kind":"refusal","issue":"wasm_unsupported"}"#.to_owned(),
            )
        },
        |r| r,
    )
    .expect_err("refusal");
    assert_eq!(refused.status(), 2);
    assert_eq!(
        refused.to_stderr_bytes(),
        b"{\"kind\":\"refusal\",\"issue\":\"wasm_unsupported\"}\n"
    );

    let trapped = execute_fab_binary_package_emitter(
        "wasm",
        EmitterRequest::emit_package_dir(pkg_dir),
        allowed,
        |_, _, _| -> (bool, i64, Vec<u8>, String) { panic!("wasm trap") },
        |r| r,
    )
    .expect_err("trap");
    assert_eq!(trapped.status(), 1);
    assert!(
        String::from_utf8(trapped.to_stderr_bytes())
            .unwrap()
            .contains("internal wasm emitter trap: wasm trap")
    );

    let sealed_value = 9u64;
    let rejected_input = execute_fab_binary_package_emitter(
        "wasm",
        EmitterRequest::emit_sealed_ir(&sealed_value),
        allowed,
        |_, _, _| (true, 0, Vec::new(), String::new()),
        |r| r,
    )
    .expect_err("sealed IR rejected");
    assert_eq!(rejected_input.status(), 64);

    let rejected_verb = execute_fab_binary_package_emitter(
        "wasm",
        EmitterRequest::build_package_dir(pkg_dir),
        &[EmitterVerb::Emit],
        |_, _, _| (true, 0, Vec::new(), String::new()),
        |r| r,
    )
    .expect_err("build rejected when only emit allowed");
    assert_eq!(rejected_verb.status(), 64);

    let frag_opts = WasmFragmentOptions {
        cache_dir: Some(PathBuf::from("/tmp/wasm-frag-cache")),
        stage_dir: Some(PathBuf::from("/tmp/wasm-frag-stage")),
        max_stage_bytes: 1_048_576,
        stats_file: Some(PathBuf::from("/tmp/wasm-frag-stats.json")),
    };
    let req_with_frags = EmitterRequest::emit_package_dir(pkg_dir).with_options(EmitterOptions {
        wasm_fragments: Some(frag_opts.clone()),
        ..EmitterOptions::default()
    });
    let frag_out = execute_fab_binary_package_emitter(
        "wasm",
        req_with_frags,
        allowed,
        |_, _, options| {
            let received = options
                .wasm_fragments
                .as_ref()
                .expect("wasm_fragments threaded through EmitterOptions");
            assert_eq!(received, &frag_opts);
            (true, 0, b"\0asm\x01\0\0\0".to_vec(), String::new())
        },
        |r| r,
    )
    .expect("fragment options ok");
    assert_eq!(frag_out.bytes, b"\0asm\x01\0\0\0");
}

#[test]
fn runtime_assets_defaults_empty_and_supports_override() {
    struct AssetEmitter;
    impl InProcessEmitter for AssetEmitter {
        fn target(&self) -> &'static str {
            "asset-test"
        }

        fn runtime_assets(&self) -> &'static [(&'static str, &'static str)] {
            &[("host.mjs", "export {};\n")]
        }

        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("{}".to_owned())
        }

        fn execute(&self, _request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            Ok(EmitterPayload::bytes(Vec::new()))
        }
    }

    assert!(MOCK.runtime_assets().is_empty());
    let with_assets = AssetEmitter;
    assert_eq!(
        with_assets.runtime_assets(),
        &[("host.mjs", "export {};\n")]
    );
}

#[derive(Debug, PartialEq, Eq)]
struct SealedHirFixture {
    tag: String,
    count: u64,
}

struct MockPass;

impl InProcessPass for MockPass {
    fn name(&self) -> &'static str {
        "mock-pass"
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(r#"{"protocol_version":1,"pass":"mock-pass"}"#.to_owned())
    }

    fn transform(&self, request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
        match request.input {
            PassInput::Document("noop") => Ok(PassOutput::Unchanged),
            PassInput::Document("fail") => Err(EmitterError::refusal(
                2,
                "mock-pass",
                "target_refusal",
                "mock_pass_refused",
                "document",
                "refused by mock pass",
            )),
            PassInput::Document(doc) => Ok(PassOutput::Document(format!(
                "{doc}|target={}|tests={}",
                request.options.target.as_deref().unwrap_or("none"),
                request.options.with_tests
            ))),
            PassInput::PackageDir { input, output } => {
                if input == output {
                    return Err(EmitterError::usage(
                        "mock-pass",
                        "input and output package dirs must differ",
                    ));
                }
                Ok(PassOutput::PackageWritten)
            }
            PassInput::SealedIr(ir) => {
                let value = ir
                    .downcast_ref::<SealedHirFixture>()
                    .ok_or_else(|| EmitterError::usage("mock-pass", "expected SealedHirFixture"))?;
                if value.count == 0 {
                    return Ok(PassOutput::Unchanged);
                }
                Ok(PassOutput::SealedIr(Box::new(SealedHirFixture {
                    tag: format!("{}:rewritten", value.tag),
                    count: value.count + 1,
                })))
            }
        }
    }
}

static MOCK_PASS: MockPass = MockPass;

#[test]
fn pass_registry_round_trip_document_package_dir_and_sealed_ir() {
    register_pass(&MOCK_PASS);
    let pass = get_pass("mock-pass").expect("registered mock pass");
    assert!(registered_passes().contains(&"mock-pass"));
    assert!(pass.supports_sealed_ir());
    assert!(
        pass.capabilities_json()
            .expect("capabilities")
            .contains("\"mock-pass\"")
    );

    let unchanged = pass
        .transform(PassRequest::document("noop"))
        .expect("noop document");
    assert!(matches!(unchanged, PassOutput::Unchanged));

    let transformed = pass
        .transform(PassRequest::document("(hir)").with_options(PassOptions {
            target: Some("rust".to_owned()),
            with_tests: true,
            config_json: Some("{}".to_owned()),
        }))
        .expect("transformed document");
    match transformed {
        PassOutput::Document(doc) => assert_eq!(doc, "(hir)|target=rust|tests=true"),
        other => panic!("unexpected pass output: {other:?}"),
    }

    let pkg = pass
        .transform(PassRequest::package_dir(
            Path::new("/tmp/in-pkg"),
            Path::new("/tmp/out-pkg"),
        ))
        .expect("package dir");
    assert!(matches!(pkg, PassOutput::PackageWritten));

    let sealed_zero = SealedHirFixture {
        tag: "keep".to_owned(),
        count: 0,
    };
    let sealed_unchanged = pass
        .transform(PassRequest::sealed_ir(&sealed_zero))
        .expect("sealed unchanged");
    assert!(matches!(sealed_unchanged, PassOutput::Unchanged));

    let sealed_in = SealedHirFixture {
        tag: "unit".to_owned(),
        count: 41,
    };
    let sealed_out = pass
        .transform(PassRequest::sealed_ir(&sealed_in))
        .expect("sealed replacement");
    match sealed_out {
        PassOutput::SealedIr(boxed) => {
            let replaced = boxed
                .downcast::<SealedHirFixture>()
                .expect("expected SealedHirFixture replacement");
            assert_eq!(
                *replaced,
                SealedHirFixture {
                    tag: "unit:rewritten".to_owned(),
                    count: 42,
                }
            );
        }
        other => panic!("unexpected sealed pass output: {other:?}"),
    }

    let err = pass
        .transform(PassRequest::document("fail"))
        .expect_err("refusal");
    assert_eq!(err.status(), 2);
}

#[test]
fn pass_registry_is_independent_from_emitter_registry_with_shared_short_name() {
    struct SharedEmitter;
    impl InProcessEmitter for SharedEmitter {
        fn target(&self) -> &'static str {
            "shared-short"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(r#"{"kind":"emitter"}"#.to_owned())
        }
        fn execute(&self, _: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            Ok(EmitterPayload::text("emitter".to_owned()))
        }
    }

    struct SharedPass;
    impl InProcessPass for SharedPass {
        fn name(&self) -> &'static str {
            "shared-short"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(r#"{"kind":"pass"}"#.to_owned())
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Document("pass".to_owned()))
        }
    }

    struct PassOnly;
    impl InProcessPass for PassOnly {
        fn name(&self) -> &'static str {
            "pass-only-registry-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("{}".to_owned())
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Unchanged)
        }
    }

    struct EmitterOnly;
    impl InProcessEmitter for EmitterOnly {
        fn target(&self) -> &'static str {
            "emitter-only-registry-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("{}".to_owned())
        }
        fn execute(&self, _: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            Ok(EmitterPayload::bytes(Vec::new()))
        }
    }

    static SHARED_EMITTER: SharedEmitter = SharedEmitter;
    static SHARED_PASS: SharedPass = SharedPass;
    static PASS_ONLY: PassOnly = PassOnly;
    static EMITTER_ONLY: EmitterOnly = EmitterOnly;

    register(&SHARED_EMITTER);
    register_pass(&SHARED_PASS);
    register_pass(&PASS_ONLY);
    register(&EMITTER_ONLY);

    let emitter = get("shared-short").expect("shared emitter");
    assert_eq!(
        emitter.capabilities_json().expect("emitter caps"),
        r#"{"kind":"emitter"}"#
    );
    let pass = get_pass("shared-short").expect("shared pass");
    assert_eq!(
        pass.capabilities_json().expect("pass caps"),
        r#"{"kind":"pass"}"#
    );

    assert!(get("pass-only-registry-test").is_none());
    assert!(!registered_targets().contains(&"pass-only-registry-test"));
    assert!(get_pass("emitter-only-registry-test").is_none());
    assert!(!registered_passes().contains(&"emitter-only-registry-test"));
    assert!(registered_targets().contains(&"shared-short"));
    assert!(registered_passes().contains(&"shared-short"));
}

#[test]
fn pass_registry_replaces_existing_handler_and_defaults_sealed_ir_false() {
    struct PassV1;
    impl InProcessPass for PassV1 {
        fn name(&self) -> &'static str {
            "replace-pass-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("v1".to_owned())
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Document("v1".to_owned()))
        }
    }

    struct PassV2;
    impl InProcessPass for PassV2 {
        fn name(&self) -> &'static str {
            "replace-pass-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("v2".to_owned())
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Document("v2".to_owned()))
        }
    }

    static V1: PassV1 = PassV1;
    static V2: PassV2 = PassV2;

    register_pass(&V1);
    let first = get_pass("replace-pass-test").expect("v1 registered");
    assert!(!first.supports_sealed_ir());
    assert_eq!(first.capabilities_json().expect("v1 caps"), "v1");

    register_pass(&V2);
    let second = get_pass("replace-pass-test").expect("v2 replaces v1");
    assert_eq!(second.capabilities_json().expect("v2 caps"), "v2");
    assert_eq!(
        registered_passes()
            .into_iter()
            .filter(|name| *name == "replace-pass-test")
            .count(),
        1
    );
}

#[test]
fn pass_registry_if_absent_and_batch_register_passes_are_idempotent() {
    struct FirstPass;
    impl InProcessPass for FirstPass {
        fn name(&self) -> &'static str {
            "idempotent-pass-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("first".to_owned())
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Unchanged)
        }
    }

    struct CollidingPass;
    impl InProcessPass for CollidingPass {
        fn name(&self) -> &'static str {
            "idempotent-pass-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("colliding".to_owned())
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Document("colliding".to_owned()))
        }
    }

    struct BatchPass;
    impl InProcessPass for BatchPass {
        fn name(&self) -> &'static str {
            "batch-pass-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("batch".to_owned())
        }
        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Unchanged)
        }
    }

    static FIRST: FirstPass = FirstPass;
    static COLLIDING: CollidingPass = CollidingPass;
    static BATCH: BatchPass = BatchPass;

    assert!(register_pass_if_absent(&FIRST));
    assert!(!register_pass_if_absent(&COLLIDING));
    assert_eq!(
        get_pass("idempotent-pass-test")
            .expect("first preserved")
            .capabilities_json()
            .expect("caps"),
        "first"
    );

    register_passes(&[&COLLIDING, &BATCH, &BATCH]);
    assert_eq!(
        get_pass("idempotent-pass-test")
            .expect("existing preserved by register_passes")
            .capabilities_json()
            .expect("caps"),
        "first"
    );
    assert_eq!(
        get_pass("batch-pass-test")
            .expect("batch pass installed")
            .capabilities_json()
            .expect("caps"),
        "batch"
    );
    assert_eq!(
        registered_passes()
            .into_iter()
            .filter(|name| *name == "batch-pass-test")
            .count(),
        1
    );
}
