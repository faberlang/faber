//! Cross-emitter Canonical HIR `format 1` byte-equality and pre-dispatch admission tests.

use std::cell::Cell;
use std::path::Path;
use std::sync::Mutex;

use super::*;

static CANONICAL_ENV_LOCK: Mutex<()> = Mutex::new(());

#[cfg(unix)]
struct EnvGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

#[cfg(unix)]
impl EnvGuard {
    fn set(key: &'static str, value: &std::ffi::OsStr) -> Self {
        let prev = std::env::var_os(key);
        // SAFETY: guarded by `CANONICAL_ENV_LOCK` for process-global env mutation in tests.
        unsafe { std::env::set_var(key, value) };
        Self { key, prev }
    }
}

#[cfg(unix)]
impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: guarded by `CANONICAL_ENV_LOCK` for process-global env mutation in tests.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[cfg(unix)]
fn install_mock_plugin(dir: &Path, name: &str, descriptor: &str) {
    use std::os::unix::fs::PermissionsExt;
    let caps_path = dir.join(format!("{name}.caps.json"));
    std::fs::write(&caps_path, descriptor).expect("write mock caps");
    let script = "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    /bin/cat \"$MOCK_CAPS\"\n    ;;\n  emit)\n    /bin/cat > \"$MOCK_RECEIVED\"\n    printf 'ok\\n'\n    ;;\n  *)\n    exit 2\n    ;;\nesac\n";
    let plugin_path = dir.join(format!("faber-emit-{name}"));
    std::fs::write(&plugin_path, script).expect("write mock plugin");
    std::fs::set_permissions(&plugin_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod mock plugin");
}

#[cfg(unix)]
#[test]
fn canonical_format_1_bytes_are_identical_across_all_target_choices() {
    let _lock = CANONICAL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().expect("tempdir");
    let _path_guard = EnvGuard::set("PATH", dir.path().as_os_str());
    let _home_guard = EnvGuard::set("HOME", dir.path().as_os_str());

    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nconst signed ANSWER = 2 + 3\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain {\n    let signed out ← ANSWER\n    assert out ≡ 5\n}\n";
    let base_config = faber_cli::package::product_locale_base();

    // Baseline direct `hir` document produced by the compiler target itself.
    let hir_baseline = radix::services::emit_executable_canonical_hir_document(
        &base_config
            .clone()
            .with_target(radix::module::codegen::Target::HirFhir),
        "prog.fab",
        source,
    )
    .expect("direct canonical hir emit");
    let hir_split =
        radix::module::driver::split_frontmatter(&hir_baseline.text).expect("split baseline");
    let hir_section = hir_split.hir_section().expect("baseline hir section");
    let hir_decoded =
        radix_hir_fhir::decode_canonical_sexp(hir_section.content).expect("decode baseline");
    let hir_bfab =
        radix_hir_fhir::encode_canonical_bfab(&hir_decoded.artifact).expect("encode baseline bfab");

    // Non-vacuity guard: widening host floats MUST alter the legacy artifact bytes for this
    // exact source (`chain` performs `f32` arithmetic), so if `emit_with_options` failed to
    // suppress `host_float_widen` on canonical plugins advertising `host_float_widen: true`,
    // the cross-emitter equality assertion below would fail.
    let widened =
        radix::services::emit_executable_hir_document(&base_config, "prog.fab", source, true)
            .expect("widened legacy emit");
    let widened_split =
        radix::module::driver::split_frontmatter(&widened.text).expect("split widened");
    let widened_section = widened_split.hir_section().expect("widened hir section");
    assert_ne!(
        hir_section.content, widened_section.content,
        "fixture must distinguish un-widened canonical HIR from host-float-widened HIR"
    );
    assert!(
        hir_section.content.contains("(format 1)")
            && !widened_section.content.contains("(format 1)"),
        "canonical and legacy envelopes must remain distinct"
    );
    let shape_hash = radix_hir_fhir::wire_shape_hash().to_string();
    assert!(
        !hir_section.content.contains(&shape_hash),
        "wire_shape_hash must not appear in canonical HIR"
    );

    // Drive real `emit_with_options` dispatch across distinct external targets (`rust`, `ts`,
    // `python`, `wasm`, `go`) with intentionally divergent capabilities (`host_float_widen`,
    // `supports_rational`, `features`, and dual vs canonical-only declarations).
    let targets = [
        (
            "rust",
            format!(
                r#"{{"protocol_version":1,"target":"rust","output_extension":"rs","host_float_widen":true,"supports_rational":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"formats":[1],"features":["rational-v1"]}}]}}"#
            ),
        ),
        (
            "ts",
            r#"{"protocol_version":1,"target":"ts","output_extension":"ts","host_float_widen":false,"supports_rational":false,"input_tiers":[{"tier":"hir","formats":[1],"features":[]}]}"#.to_owned(),
        ),
        (
            "python",
            r#"{"protocol_version":1,"target":"python","output_extension":"py","host_float_widen":true,"supports_rational":false,"supports_package":true,"supports_build":true,"distinct_build_verb":true,"package_files_v1":true,"input_tiers":[{"tier":"hir","formats":[1],"features":[]}]}"#.to_owned(),
        ),
        (
            "wasm",
            format!(
                r#"{{"protocol_version":1,"target":"wasm","output_extension":"wasm","host_float_widen":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"formats":[1],"features":[]}}]}}"#
            ),
        ),
        (
            "go",
            r#"{"protocol_version":1,"target":"go","output_extension":"go","host_float_widen":true,"supports_rational":false,"input_tiers":[{"tier":"hir","formats":[1],"features":[]}]}"#.to_owned(),
        ),
    ];

    let mut first_sent: Option<String> = None;
    for (label, descriptor) in &targets {
        install_mock_plugin(dir.path(), label, descriptor);
        let received = dir.path().join(format!("received_{label}.fab"));
        let output = dir.path().join(format!("out_{label}.txt"));
        let caps_path = dir.path().join(format!("{label}.caps.json"));
        let _c = EnvGuard::set("MOCK_CAPS", caps_path.as_os_str());
        let _r = EnvGuard::set("MOCK_RECEIVED", received.as_os_str());

        let saw_canonical = Cell::new(false);
        let saw_widen = Cell::new(true);
        let prepare = |tier: Tier, req: &TierInput<'_>| {
            assert_eq!(tier, Tier::Hir, "target {label}");
            saw_canonical.set(req.hir_canonical);
            saw_widen.set(req.host_float_widen);
            let out = if req.hir_canonical && !req.host_float_widen {
                radix::services::emit_executable_canonical_hir_document(
                    &base_config,
                    "prog.fab",
                    source,
                )
            } else {
                radix::services::emit_executable_hir_document(
                    &base_config,
                    "prog.fab",
                    source,
                    req.host_float_widen,
                )
            }
            .unwrap_or_else(|diags| panic!("prepare failed for {label}: {diags:?}"));
            Ok(out.text)
        };

        emit_with_options(
            EmitRequest {
                target: label,
                input: "prog.fab",
                stdin: None,
                output: Some(&output),
                build_dir: None,
                cache: false,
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
                destination: super::OutputDestination::SingleFile,
            },
            |_| true,
            &prepare,
        )
        .unwrap_or_else(|err| panic!("emit failed for {label}: {err:?}"));

        assert!(
            saw_canonical.get(),
            "target {label} must negotiate canonical HIR format 1"
        );
        assert!(
            !saw_widen.get(),
            "target {label} must suppress pre-encode host_float_widen on canonical format 1"
        );

        let sent = std::fs::read_to_string(&received).expect("read plugin stdin");
        let sent_split = radix::module::driver::split_frontmatter(&sent).expect("split sent");
        let sent_section = sent_split.hir_section().expect("sent hir section");
        assert_eq!(
            sent_section.content, hir_section.content,
            "Canonical HIR format 1 payload bytes diverged for target `{label}`"
        );
        match &first_sent {
            None => first_sent = Some(sent.clone()),
            Some(expected) => assert_eq!(
                sent, *expected,
                "Canonical HIR format 1 bundled stdin bytes diverged for target `{label}`"
            ),
        }
        let sent_decoded =
            radix_hir_fhir::decode_canonical_sexp(sent_section.content).expect("decode sent");
        let sent_bfab = radix_hir_fhir::encode_canonical_bfab(&sent_decoded.artifact)
            .expect("encode sent bfab");
        assert_eq!(
            sent_bfab, hir_bfab,
            "Canonical HIR format 1 BFAB v1 bytes diverged for target `{label}`"
        );
    }
}

#[cfg(unix)]
#[test]
fn canonical_format_1_admission_gates_features_before_stdin_and_keeps_legacy_169() {
    let _lock = CANONICAL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().expect("tempdir");
    let plain_caps = r#"{"protocol_version":1,"target":"canonplain","output_extension":"out","input_tiers":[{"tier":"hir","formats":[1],"features":[]}]}"#;
    let rat_caps = r#"{"protocol_version":1,"target":"canonrat","output_extension":"out","supports_rational":false,"input_tiers":[{"tier":"hir","formats":[1],"features":["rational-v1"]}]}"#;
    let legacy_caps = format!(
        r#"{{"protocol_version":1,"target":"legacy169","output_extension":"out","supports_rational":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
    );
    let dual_caps = format!(
        r#"{{"protocol_version":1,"target":"dualhir","output_extension":"out","input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"formats":[1],"features":[]}}]}}"#
    );
    let multitier_caps = format!(
        r#"{{"protocol_version":1,"target":"dualmix","output_extension":"out","supports_rational":false,"input_tiers":[{{"tier":"hir","formats":[1],"features":["rational-v1"]}},{{"tier":"mir","schema_version":{PACKAGE_MIR_SCHEMA}}}]}}"#
    );
    install_mock_plugin(dir.path(), "canonplain", plain_caps);
    install_mock_plugin(dir.path(), "canonrat", rat_caps);
    install_mock_plugin(dir.path(), "legacy169", &legacy_caps);
    install_mock_plugin(dir.path(), "dualhir", &dual_caps);
    install_mock_plugin(dir.path(), "dualmix", &multitier_caps);

    let _path_guard = EnvGuard::set("PATH", dir.path().as_os_str());
    let _home_guard = EnvGuard::set("HOME", dir.path().as_os_str());

    let plain_source =
        "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(hir (format 1) (requires ()))\n";
    let rational_source =
        "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(hir (format 1) (requires (rational-v1)))\n";
    let legacy_source =
        format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(artifact (header {HIR_SCHEMA} 0))\n");

    // 1. Canonical format-1 plugin with `features: []` succeeds on plain `(requires ())`.
    let rec_plain = dir.path().join("rec_plain.fab");
    let out_plain = dir.path().join("out_plain.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("canonplain.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_plain.as_os_str());
        let saw_canonical = Cell::new(false);
        let prepare = |tier: Tier, req: &TierInput<'_>| {
            assert_eq!(tier, Tier::Hir);
            saw_canonical.set(req.hir_canonical);
            Ok(plain_source.to_owned())
        };
        emit_with_options(
            EmitRequest {
                target: "canonplain",
                input: "plain.fab",
                stdin: None,
                output: Some(&out_plain),
                build_dir: None,
                cache: false,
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
                destination: super::OutputDestination::SingleFile,
            },
            |_| true,
            &prepare,
        )
        .expect("plain program must succeed on features:[] canonical plugin");
        assert!(
            saw_canonical.get(),
            "canonical format 1 must set hir_canonical=true"
        );
        assert!(
            rec_plain.exists(),
            "plugin stdin must receive canonical document"
        );
        let sent = std::fs::read_to_string(&rec_plain).expect("read sent");
        assert!(sent.contains("(hir (format 1) (requires ()))"));
    }

    // 2. Canonical format-1 plugin with `features: []` fails with E1979 BEFORE opening plugin stdin
    //    when a program requires `rational-v1`.
    let rec_fail = dir.path().join("rec_fail.fab");
    let out_fail = dir.path().join("out_fail.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("canonplain.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_fail.as_os_str());
        let prepare = |_tier: Tier, _req: &TierInput<'_>| Ok(rational_source.to_owned());
        let err = emit_with_options(
            EmitRequest {
                target: "canonplain",
                input: "rat.fab",
                stdin: None,
                output: Some(&out_fail),
                build_dir: None,
                cache: false,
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
                destination: super::OutputDestination::SingleFile,
            },
            |_| true,
            &prepare,
        )
        .expect_err("feature-bearing program must fail with E1979");
        assert_eq!(err.status, faber_cli::exit_status::DATA_ERROR);
        assert!(err.rendered);
        let rendered = err.to_string();
        assert!(
            rendered.contains("rational-v1"),
            "diagnostic must name missing feature: {rendered}"
        );
        assert!(
            !rec_fail.exists(),
            "plugin stdin must NEVER be opened on E1979 refusal"
        );
        assert!(
            !out_fail.exists(),
            "output file must not be created on E1979 refusal"
        );
    }

    // 3. Canonical format-1 HIR-only plugin with `features: ["rational-v1"]` (even with legacy
    //    `supports_rational: false`) accepts `rational-v1` programs cleanly.
    let rec_rat = dir.path().join("rec_rat.fab");
    let out_rat = dir.path().join("out_rat.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("canonrat.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_rat.as_os_str());
        let prepare = |_tier: Tier, _req: &TierInput<'_>| Ok(rational_source.to_owned());
        emit_with_options(
            EmitRequest {
                target: "canonrat",
                input: "rat.fab",
                stdin: None,
                output: Some(&out_rat),
                build_dir: None,
                cache: false,
                package: false,
                emit_library: false,
                asm: false,
                library_home: None,
                rational: Some(radix_codegen_shared::rational_target_unsupported(
                    "canonrat",
                )),
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
                with_tests: false,
                locale: None,
                release: false,
                sealed_ir_eligible: false,
                destination: super::OutputDestination::SingleFile,
            },
            |_| true,
            &prepare,
        )
        .expect(
            "canonical plugin with rational-v1 feature must pass even with supports_rational=false",
        );
        assert!(rec_rat.exists());
    }

    // 4. Transitional multi-tier plugin (canonical HIR with `rational-v1` + legacy MIR +
    //    `supports_rational: false`) MUST still reject rational programs before opening stdin.
    let rec_mix = dir.path().join("rec_mix.fab");
    let out_mix = dir.path().join("out_mix.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("dualmix.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_mix.as_os_str());
        let prepare = |_tier: Tier, _req: &TierInput<'_>| Ok(rational_source.to_owned());
        let err = emit_with_options(
            EmitRequest {
                target: "dualmix",
                input: "rat.fab",
                stdin: None,
                output: Some(&out_mix),
                build_dir: None,
                cache: false,
                package: false,
                emit_library: false,
                asm: false,
                library_home: None,
                rational: Some(radix_codegen_shared::rational_target_unsupported("dualmix")),
                preflight_package: None,
                deferred_preflight: None,
                cache_mode: None,
                program_requires: &[],
                with_tests: false,
                locale: None,
                release: false,
                sealed_ir_eligible: false,
                destination: super::OutputDestination::SingleFile,
            },
            |_| true,
            &prepare,
        )
        .expect_err("multi-tier plugin with legacy MIR and supports_rational=false must reject");
        assert_eq!(err.status, faber_cli::exit_status::DATA_ERROR);
        assert!(
            !rec_mix.exists(),
            "plugin stdin must NEVER be opened when legacy non-HIR tier rejects rational"
        );
    }

    // 5. Legacy schema-169 plugin continues negotiating Legacy 169 cleanly.
    let rec_legacy = dir.path().join("rec_legacy.fab");
    let out_legacy = dir.path().join("out_legacy.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("legacy169.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_legacy.as_os_str());
        let saw_canonical = Cell::new(true);
        let prepare = |_tier: Tier, req: &TierInput<'_>| {
            saw_canonical.set(req.hir_canonical);
            Ok(legacy_source.clone())
        };
        emit_with_options(
            EmitRequest {
                target: "legacy169",
                input: "legacy.fab",
                stdin: None,
                output: Some(&out_legacy),
                build_dir: None,
                cache: false,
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
                destination: super::OutputDestination::SingleFile,
            },
            |_| true,
            &prepare,
        )
        .expect("legacy schema-169 plugin must negotiate cleanly");
        assert!(
            !saw_canonical.get(),
            "legacy plugin must negotiate hir_canonical=false"
        );
        assert!(rec_legacy.exists());
    }

    // 6. Dual-capable plugin (schema 169 + formats [1]) prefers Canonical format 1.
    let rec_dual = dir.path().join("rec_dual.fab");
    let out_dual = dir.path().join("out_dual.txt");
    {
        let _c = EnvGuard::set(
            "MOCK_CAPS",
            dir.path().join("dualhir.caps.json").as_os_str(),
        );
        let _r = EnvGuard::set("MOCK_RECEIVED", rec_dual.as_os_str());
        let saw_canonical = Cell::new(false);
        let prepare = |_tier: Tier, req: &TierInput<'_>| {
            saw_canonical.set(req.hir_canonical);
            Ok(plain_source.to_owned())
        };
        emit_with_options(
            EmitRequest {
                target: "dualhir",
                input: "plain.fab",
                stdin: None,
                output: Some(&out_dual),
                build_dir: None,
                cache: false,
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
                destination: super::OutputDestination::SingleFile,
            },
            |_| true,
            &prepare,
        )
        .expect("dual-capable plugin must negotiate canonical format 1");
        assert!(
            saw_canonical.get(),
            "dual-capable plugin must prefer canonical format 1"
        );
        assert!(rec_dual.exists());
    }
}

#[test]
fn in_process_sealed_ir_dispatches_single_file_and_package_without_prepare_hook() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SealedHirMockEmitter {
        single_hits: AtomicUsize,
        package_hits: AtomicUsize,
        package_modules: AtomicUsize,
    }

    impl faber_emitter_api::InProcessEmitter for SealedHirMockEmitter {
        fn target(&self) -> &'static str {
            "sealedhirtest"
        }

        fn supports_sealed_ir(&self) -> bool {
            true
        }

        fn capabilities_json(&self) -> Result<String, faber_emitter_api::EmitterError> {
            Ok(r#"{"protocol_version":1,"target":"sealedhirtest","output_extension":"txt","supports_package":true,"host_float_widen":false,"supports_rational":true,"package_omit_local_providers":true,"input_tiers":[{"tier":"hir","formats":[1],"features":["rational-v1"]}]}"#.to_owned())
        }

        fn execute(
            &self,
            request: faber_emitter_api::EmitterRequest<'_>,
        ) -> Result<faber_emitter_api::EmitterPayload, faber_emitter_api::EmitterError> {
            match request.input {
                faber_emitter_api::EmitterInput::SealedIr(ir) => {
                    if ir.downcast_ref::<radix_hir_fhir::HirArtifact>().is_some() {
                        self.single_hits.fetch_add(1, Ordering::SeqCst);
                        return Ok(faber_emitter_api::EmitterPayload::text(
                            "sealed-single\n".to_owned(),
                        ));
                    }
                    if let Some((pkg, artifacts)) = ir.downcast_ref::<(
                        radix_hir_fhir::emitter_package::EmitterPackage,
                        Vec<radix_hir_fhir::HirArtifact>,
                    )>() {
                        assert_eq!(
                            pkg.modules.len(),
                            artifacts.len(),
                            "package module records and artifacts must stay 1:1"
                        );
                        self.package_hits.fetch_add(1, Ordering::SeqCst);
                        self.package_modules
                            .store(artifacts.len(), Ordering::SeqCst);
                        return Ok(faber_emitter_api::EmitterPayload::text(
                            "sealed-package\n".to_owned(),
                        ));
                    }
                    Err(faber_emitter_api::EmitterError::usage(
                        "sealedhirtest",
                        "unexpected sealed IR payload type",
                    ))
                }
                _ => Err(faber_emitter_api::EmitterError::usage(
                    "sealedhirtest",
                    "expected sealed IR input",
                )),
            }
        }
    }

    static MOCK: SealedHirMockEmitter = SealedHirMockEmitter {
        single_hits: AtomicUsize::new(0),
        package_hits: AtomicUsize::new(0),
        package_modules: AtomicUsize::new(0),
    };
    faber_emitter_api::register(&MOCK);

    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Single-file sealed HIR dispatch (preflight reuse + zero prepare calls).
    let single_src = dir.path().join("single.fab");
    std::fs::write(
        &single_src,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 42\n    assert x ≡ 42\n}\n",
    )
    .expect("write single.fab");
    let single_out = dir.path().join("single.txt");
    let prepare_calls = Cell::new(0usize);
    let panic_prepare = |_tier: Tier, _req: &TierInput<'_>| -> Result<String, Failure> {
        prepare_calls.set(prepare_calls.get() + 1);
        Err(Failure::from(
            "prepare hook must not run on sealed IR path".to_owned(),
        ))
    };
    let preflight = preflight_external_input(
        "sealedhirtest",
        single_src.to_str().expect("utf8"),
        None,
        None,
        false,
        true,
    )
    .expect("preflight single");
    emit_with_options(
        EmitRequest {
            target: "sealedhirtest",
            input: single_src.to_str().expect("utf8"),
            stdin: None,
            output: Some(&single_out),
            build_dir: None,
            cache: false,
            package: false,
            emit_library: false,
            asm: false,
            library_home: None,
            rational: preflight.rational,
            preflight_package: preflight.package,
            deferred_preflight: None,
            cache_mode: None,
            program_requires: &[],
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: true,
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &panic_prepare,
    )
    .expect("single-file sealed HIR emit");
    assert_eq!(prepare_calls.get(), 0);
    assert_eq!(MOCK.single_hits.load(Ordering::SeqCst), 1);
    assert_eq!(
        std::fs::read_to_string(&single_out).expect("read single out"),
        "sealed-single\n"
    );

    // 2. Package sealed HIR dispatch (zero TempDir / package.json / prepare calls).
    let pkg_dir = dir.path().join("pkg");
    let src_dir = pkg_dir.join("src");
    std::fs::create_dir_all(&src_dir).expect("mkdir pkg/src");
    std::fs::write(
        pkg_dir.join("faber.toml"),
        "[package]\nname = \"sealed_pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nentry = \"main.fab\"\n",
    )
    .expect("write faber.toml");
    std::fs::write(
        src_dir.join("helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn answer() → signed { return 42 }\n",
    )
    .expect("write helper.fab");
    std::fs::write(
        src_dir.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\"\nmain {\n    assert helper.answer() ≡ 42\n}\n",
    )
    .expect("write main.fab");
    let pkg_out = dir.path().join("pkg.txt");
    let pkg_preflight = preflight_external_input(
        "sealedhirtest",
        pkg_dir.to_str().expect("utf8"),
        None,
        None,
        false,
        true,
    )
    .expect("preflight pkg");
    emit_with_options(
        EmitRequest {
            target: "sealedhirtest",
            input: pkg_dir.to_str().expect("utf8"),
            stdin: None,
            output: Some(&pkg_out),
            build_dir: None,
            cache: false,
            package: true,
            emit_library: false,
            asm: false,
            library_home: None,
            rational: pkg_preflight.rational,
            preflight_package: pkg_preflight.package,
            deferred_preflight: None,
            cache_mode: None,
            program_requires: &[],
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: true,
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &panic_prepare,
    )
    .expect("package sealed HIR emit");
    assert_eq!(prepare_calls.get(), 0);
    assert_eq!(MOCK.package_hits.load(Ordering::SeqCst), 1);
    assert_eq!(MOCK.package_modules.load(Ordering::SeqCst), 2);
    assert_eq!(
        std::fs::read_to_string(&pkg_out).expect("read pkg out"),
        "sealed-package\n"
    );
}

#[test]
fn in_process_sealed_hir_matches_document_bytes_and_honors_document_fallbacks() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn extract_hir_sexp_payload(doc: &str) -> &str {
        let mut offset = 0;
        for line in doc.split_inclusive('\n') {
            offset += line.len();
            if line.starts_with("+++ sexp hir") {
                return &doc[offset..];
            }
        }
        panic!("document is missing a `+++ sexp hir` section");
    }

    fn prepare_canonical_hir_in_process(
        tier: Tier,
        req: &TierInput<'_>,
    ) -> Result<String, Failure> {
        assert_eq!(tier, Tier::Hir, "expected HIR tier request");
        assert!(
            req.hir_canonical,
            "dual-capable mock must negotiate canonical HIR format 1"
        );
        let (name, source) = match req.stdin {
            Some(bytes) => (
                "<stdin>".to_owned(),
                std::str::from_utf8(bytes).expect("utf8 stdin").to_owned(),
            ),
            None => (
                req.input.to_owned(),
                std::fs::read_to_string(req.input).expect("read source"),
            ),
        };
        let config = faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir);
        let output =
            radix::services::emit_executable_canonical_hir_document(&config, &name, &source)
                .map_err(|diagnostics| {
                    Failure::from(format!("canonical HIR prepare failed: {diagnostics:?}"))
                })?;
        Ok(output.text)
    }

    struct ParityMockEmitter {
        sealed_hits: AtomicUsize,
        document_hits: AtomicUsize,
    }

    impl faber_emitter_api::InProcessEmitter for ParityMockEmitter {
        fn target(&self) -> &'static str {
            "sealedhirparitytest"
        }

        fn supports_sealed_ir(&self) -> bool {
            true
        }

        fn capabilities_json(&self) -> Result<String, faber_emitter_api::EmitterError> {
            Ok(r#"{"protocol_version":1,"target":"sealedhirparitytest","output_extension":"txt","supports_package":true,"host_float_widen":false,"supports_rational":true,"package_omit_local_providers":true,"cache_section":"lean model","input_tiers":[{"tier":"hir","formats":[1],"features":["rational-v1"]}]}"#.to_owned())
        }

        fn execute(
            &self,
            request: faber_emitter_api::EmitterRequest<'_>,
        ) -> Result<faber_emitter_api::EmitterPayload, faber_emitter_api::EmitterError> {
            match request.input {
                faber_emitter_api::EmitterInput::SealedIr(ir) => {
                    let Some(artifact) = ir.downcast_ref::<radix_hir_fhir::HirArtifact>() else {
                        return Err(faber_emitter_api::EmitterError::usage(
                            "sealedhirparitytest",
                            "unexpected sealed IR payload type",
                        ));
                    };
                    self.sealed_hits.fetch_add(1, Ordering::SeqCst);
                    let mut payload =
                        radix_hir_fhir::encode_canonical_sexp(artifact).map_err(|error| {
                            faber_emitter_api::EmitterError::usage(
                                "sealedhirparitytest",
                                format!("encode_canonical_sexp failed: {error}"),
                            )
                        })?;
                    if !payload.ends_with('\n') {
                        payload.push('\n');
                    }
                    Ok(faber_emitter_api::EmitterPayload::text(payload))
                }
                faber_emitter_api::EmitterInput::Document(doc) => {
                    self.document_hits.fetch_add(1, Ordering::SeqCst);
                    let payload = extract_hir_sexp_payload(doc);
                    Ok(faber_emitter_api::EmitterPayload::text(payload.to_owned()))
                }
                _ => Err(faber_emitter_api::EmitterError::usage(
                    "sealedhirparitytest",
                    "unexpected emitter input variant",
                )),
            }
        }
    }

    static MOCK: ParityMockEmitter = ParityMockEmitter {
        sealed_hits: AtomicUsize::new(0),
        document_hits: AtomicUsize::new(0),
    };
    faber_emitter_api::register(&MOCK);

    let dir = tempfile::tempdir().expect("tempdir");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 42\n    assert x ≡ 42\n}\n";
    let src_path = dir.path().join("parity.fab");
    std::fs::write(&src_path, source).expect("write parity.fab");
    let src_str = src_path.to_str().expect("utf8");

    let prepare_calls = Cell::new(0usize);
    let panic_prepare = |_tier: Tier, _req: &TierInput<'_>| -> Result<String, Failure> {
        prepare_calls.set(prepare_calls.get() + 1);
        Err(Failure::from(
            "prepare hook must not run on sealed IR path".to_owned(),
        ))
    };
    let doc_prepare = |tier: Tier, req: &TierInput<'_>| -> Result<String, Failure> {
        prepare_calls.set(prepare_calls.get() + 1);
        prepare_canonical_hir_in_process(tier, req)
    };

    // 1. File path: sealed-IR fast path via `prepare_sealed_hir_artifact` (no preflight reuse).
    let sealed_file_out = dir.path().join("sealed_file.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedhirparitytest",
            input: src_str,
            stdin: None,
            output: Some(&sealed_file_out),
            build_dir: None,
            cache: false,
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
            sealed_ir_eligible: true,
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &panic_prepare,
    )
    .expect("sealed file emit");
    assert_eq!(prepare_calls.get(), 0);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 1);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 0);

    // 2. File path: document route (`sealed_ir_eligible: false`).
    let doc_file_out = dir.path().join("doc_file.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedhirparitytest",
            input: src_str,
            stdin: None,
            output: Some(&doc_file_out),
            build_dir: None,
            cache: false,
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
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &doc_prepare,
    )
    .expect("document file emit");
    assert_eq!(prepare_calls.get(), 1);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 1);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 1);

    let sealed_file_bytes = std::fs::read(&sealed_file_out).expect("read sealed_file.txt");
    let doc_file_bytes = std::fs::read(&doc_file_out).expect("read doc_file.txt");
    let sealed_file_text = std::str::from_utf8(&sealed_file_bytes).expect("utf8 canonical HIR");
    let header = radix_hir_fhir::decode_canonical_header_sexp(sealed_file_text)
        .expect("expected valid canonical HIR format 1 header");
    assert_eq!(header.format, radix_hir_fhir::CANONICAL_FORMAT_VERSION);
    assert_eq!(
        sealed_file_bytes, doc_file_bytes,
        "sealed-IR file output must be byte-identical to document output"
    );

    // 3. File path with preflight reuse (`prepare_sealed_single_hir_from_preflight`).
    //    Reuses package analysis while populating `source_identity.content_hash`
    //    to match standalone `prepare_sealed_hir_artifact` and the document route.
    let sealed_preflight_out = dir.path().join("sealed_preflight.txt");
    let preflight =
        preflight_external_input("sealedhirparitytest", src_str, None, None, false, true)
            .expect("preflight file");
    emit_with_options(
        EmitRequest {
            target: "sealedhirparitytest",
            input: src_str,
            stdin: None,
            output: Some(&sealed_preflight_out),
            build_dir: None,
            cache: false,
            package: false,
            emit_library: false,
            asm: false,
            library_home: None,
            rational: preflight.rational,
            preflight_package: preflight.package,
            deferred_preflight: None,
            cache_mode: None,
            program_requires: &[],
            with_tests: false,
            locale: None,
            release: false,
            sealed_ir_eligible: true,
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &panic_prepare,
    )
    .expect("sealed preflight file emit");
    assert_eq!(prepare_calls.get(), 1);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 2);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 1);
    let preflight_bytes = std::fs::read(&sealed_preflight_out).expect("read sealed_preflight.txt");
    let preflight_text = std::str::from_utf8(&preflight_bytes).expect("utf8 preflight HIR");
    let preflight_doc = radix_hir_fhir::decode_canonical_sexp(preflight_text)
        .expect("decode preflight canonical HIR");
    let standalone_doc = radix_hir_fhir::decode_canonical_sexp(sealed_file_text)
        .expect("decode standalone canonical HIR");
    assert!(
        !preflight_doc
            .artifact
            .source_identity
            .content_hash
            .is_empty()
    );
    assert_eq!(
        preflight_doc.artifact.source_identity.content_hash,
        standalone_doc.artifact.source_identity.content_hash,
        "preflight-reused sealed HIR content_hash must match standalone/document hash"
    );
    assert_eq!(
        preflight_bytes, doc_file_bytes,
        "preflight-reused sealed HIR must be byte-identical to document output"
    );

    // 4. Stdin path: exercises `prepare_sealed_hir_artifact` directly (no preflight reuse).
    let sealed_stdin_out = dir.path().join("sealed_stdin.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedhirparitytest",
            input: "-",
            stdin: Some(source.as_bytes()),
            output: Some(&sealed_stdin_out),
            build_dir: None,
            cache: false,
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
            sealed_ir_eligible: true,
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &panic_prepare,
    )
    .expect("sealed stdin emit");
    assert_eq!(prepare_calls.get(), 1);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 3);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 1);

    let doc_stdin_out = dir.path().join("doc_stdin.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedhirparitytest",
            input: "-",
            stdin: Some(source.as_bytes()),
            output: Some(&doc_stdin_out),
            build_dir: None,
            cache: false,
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
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &doc_prepare,
    )
    .expect("document stdin emit");
    assert_eq!(prepare_calls.get(), 2);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 3);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 2);

    assert_eq!(
        std::fs::read(&sealed_stdin_out).expect("read sealed_stdin.txt"),
        std::fs::read(&doc_stdin_out).expect("read doc_stdin.txt"),
        "sealed-IR stdin output must be byte-identical to document output"
    );

    // 5. `emit_with_mode_checked` forces `sealed_ir_eligible: false` -> Document route.
    let mode_checked_out = dir.path().join("mode_checked.txt");
    emit_with_mode_checked(
        "sealedhirparitytest",
        src_str,
        None,
        Some(&mode_checked_out),
        None,
        false,
        None,
        None,
        |_| true,
        &doc_prepare,
    )
    .expect("emit_with_mode_checked");
    assert_eq!(prepare_calls.get(), 3);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 3);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 3);
    assert_eq!(
        std::fs::read(&mode_checked_out).expect("read mode_checked.txt"),
        doc_file_bytes
    );

    // 6. `emit_cache_with` routes through Document rather than SealedIr.
    let cache_src = dir.path().join("cache_emit.fab");
    std::fs::write(&cache_src, source).expect("write cache_emit.fab");
    emit_cache_with(
        "sealedhirparitytest",
        cache_src.to_str().expect("utf8"),
        &doc_prepare,
    )
    .expect("emit_cache_with");
    assert_eq!(prepare_calls.get(), 4);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 3);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 4);

    // 7. Explicit `cache: true` overrides `sealed_ir_eligible: true` -> Document route.
    let cache_override_src = dir.path().join("cache_override.fab");
    std::fs::write(&cache_override_src, source).expect("write cache_override.fab");
    emit_with_options(
        EmitRequest {
            target: "sealedhirparitytest",
            input: cache_override_src.to_str().expect("utf8"),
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
            sealed_ir_eligible: true,
            destination: super::OutputDestination::Stdout,
        },
        |_| true,
        &doc_prepare,
    )
    .expect("cache override emit");
    assert_eq!(prepare_calls.get(), 5);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 3);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 5);
}

#[cfg(all(test, feature = "private-tests"))]
#[test]
fn emit_with_requirements_routes_through_document_path() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn extract_hir_sexp_payload(doc: &str) -> &str {
        let mut offset = 0;
        for line in doc.split_inclusive('\n') {
            offset += line.len();
            if line.starts_with("+++ sexp hir") {
                return &doc[offset..];
            }
        }
        panic!("document is missing a `+++ sexp hir` section");
    }

    struct ReqMockEmitter {
        sealed_hits: AtomicUsize,
        document_hits: AtomicUsize,
    }

    impl faber_emitter_api::InProcessEmitter for ReqMockEmitter {
        fn target(&self) -> &'static str {
            "sealedhirreqtest"
        }

        fn supports_sealed_ir(&self) -> bool {
            true
        }

        fn capabilities_json(&self) -> Result<String, faber_emitter_api::EmitterError> {
            Ok(r#"{"protocol_version":1,"target":"sealedhirreqtest","output_extension":"txt","supports_package":false,"host_float_widen":false,"supports_rational":true,"package_omit_local_providers":true,"cache_section":"lean model","input_tiers":[{"tier":"hir","formats":[1],"features":["rational-v1"]}]}"#.to_owned())
        }

        fn execute(
            &self,
            request: faber_emitter_api::EmitterRequest<'_>,
        ) -> Result<faber_emitter_api::EmitterPayload, faber_emitter_api::EmitterError> {
            match request.input {
                faber_emitter_api::EmitterInput::SealedIr(_) => {
                    self.sealed_hits.fetch_add(1, Ordering::SeqCst);
                    Err(faber_emitter_api::EmitterError::usage(
                        "sealedhirreqtest",
                        "emit_with_requirements must not take the sealed-IR route",
                    ))
                }
                faber_emitter_api::EmitterInput::Document(doc) => {
                    self.document_hits.fetch_add(1, Ordering::SeqCst);
                    let payload = extract_hir_sexp_payload(doc);
                    Ok(faber_emitter_api::EmitterPayload::text(payload.to_owned()))
                }
                _ => Err(faber_emitter_api::EmitterError::usage(
                    "sealedhirreqtest",
                    "unexpected emitter input variant",
                )),
            }
        }
    }

    static MOCK: ReqMockEmitter = ReqMockEmitter {
        sealed_hits: AtomicUsize::new(0),
        document_hits: AtomicUsize::new(0),
    };
    faber_emitter_api::register(&MOCK);

    let dir = tempfile::tempdir().expect("tempdir");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 42\n    assert x ≡ 42\n}\n";
    let src_path = dir.path().join("req.fab");
    std::fs::write(&src_path, source).expect("write req.fab");
    let src_str = src_path.to_str().expect("utf8");

    let prepare_calls = Cell::new(0usize);
    let doc_prepare = |tier: Tier, req: &TierInput<'_>| -> Result<String, Failure> {
        prepare_calls.set(prepare_calls.get() + 1);
        assert_eq!(tier, Tier::Hir, "expected HIR tier request");
        assert!(
            req.hir_canonical,
            "dual-capable mock must negotiate canonical HIR format 1"
        );
        let source = std::fs::read_to_string(req.input).expect("read source");
        let config = faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir);
        let output =
            radix::services::emit_executable_canonical_hir_document(&config, req.input, &source)
                .map_err(|diagnostics| {
                    Failure::from(format!("canonical HIR prepare failed: {diagnostics:?}"))
                })?;
        Ok(output.text)
    };

    let empty_out = dir.path().join("req_empty.txt");
    emit_with_requirements(
        "sealedhirreqtest",
        src_str,
        None,
        Some(&empty_out),
        &[],
        &doc_prepare,
    )
    .expect("emit_with_requirements empty");
    assert_eq!(prepare_calls.get(), 1);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 0);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 1);

    let empty_bytes = std::fs::read(&empty_out).expect("read req_empty.txt");
    let empty_text = std::str::from_utf8(&empty_bytes).expect("utf8 canonical HIR");
    let header = radix_hir_fhir::decode_canonical_header_sexp(empty_text)
        .expect("expected valid canonical HIR format 1 header");
    assert_eq!(header.format, radix_hir_fhir::CANONICAL_FORMAT_VERSION);

    let supported_reqs = [RequiredFeature::new("rational-v1")];
    let supported_out = dir.path().join("req_supported.txt");
    emit_with_requirements(
        "sealedhirreqtest",
        src_str,
        None,
        Some(&supported_out),
        &[(Tier::Hir, &supported_reqs)],
        &doc_prepare,
    )
    .expect("emit_with_requirements supported");
    assert_eq!(prepare_calls.get(), 2);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 0);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 2);
    assert_eq!(
        std::fs::read(&supported_out).expect("read req_supported.txt"),
        empty_bytes
    );
}

#[cfg(feature = "lir")]
#[test]
fn in_process_sealed_lir_matches_document_bytes() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn extract_lir_sexp_payload(doc: &str) -> &str {
        let mut offset = 0;
        for line in doc.split_inclusive('\n') {
            offset += line.len();
            if line.starts_with("+++ sexp lir") {
                return &doc[offset..];
            }
        }
        panic!("document is missing a `+++ sexp lir` section");
    }

    fn prepare_canonical_lir_in_process(
        tier: Tier,
        req: &TierInput<'_>,
    ) -> Result<String, Failure> {
        assert_eq!(tier, Tier::Lir, "expected LIR tier request");
        assert!(
            req.lir_canonical,
            "LIR format-1 mock must negotiate canonical LIR"
        );
        let (name, source) = match req.stdin {
            Some(bytes) => (
                "<stdin>".to_owned(),
                std::str::from_utf8(bytes).expect("utf8 stdin").to_owned(),
            ),
            None => (
                req.input.to_owned(),
                std::fs::read_to_string(req.input).expect("read source"),
            ),
        };
        let config = faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::MirClif);
        let output =
            radix::services::emit_portable_lir_document_with_format(&name, &source, config, true)
                .map_err(|messages| {
                Failure::from(format!("canonical LIR prepare failed: {messages:?}"))
            })?;
        Ok(output.text)
    }

    struct LirParityMockEmitter {
        sealed_hits: AtomicUsize,
        document_hits: AtomicUsize,
    }

    impl faber_emitter_api::InProcessEmitter for LirParityMockEmitter {
        fn target(&self) -> &'static str {
            "sealedlirparitytest"
        }

        fn supports_sealed_ir(&self) -> bool {
            true
        }

        fn capabilities_json(&self) -> Result<String, faber_emitter_api::EmitterError> {
            Ok(r#"{"protocol_version":1,"target":"sealedlirparitytest","output_extension":"txt","supports_package":false,"host_float_widen":false,"supports_rational":true,"package_omit_local_providers":true,"cache_section":"lean model","input_tiers":[{"tier":"lir","formats":[1],"features":["int-64-v1"]}]}"#.to_owned())
        }

        fn execute(
            &self,
            request: faber_emitter_api::EmitterRequest<'_>,
        ) -> Result<faber_emitter_api::EmitterPayload, faber_emitter_api::EmitterError> {
            match request.input {
                faber_emitter_api::EmitterInput::SealedIr(ir) => {
                    let Some(program) = ir.downcast_ref::<radix_lir::Program>() else {
                        return Err(faber_emitter_api::EmitterError::usage(
                            "sealedlirparitytest",
                            "unexpected sealed IR payload type",
                        ));
                    };
                    self.sealed_hits.fetch_add(1, Ordering::SeqCst);
                    let mut payload = radix_lir::sexp::encode_canonical(program).to_string_pretty();
                    if !payload.ends_with('\n') {
                        payload.push('\n');
                    }
                    Ok(faber_emitter_api::EmitterPayload::text(payload))
                }
                faber_emitter_api::EmitterInput::Document(doc) => {
                    self.document_hits.fetch_add(1, Ordering::SeqCst);
                    let payload = extract_lir_sexp_payload(doc);
                    Ok(faber_emitter_api::EmitterPayload::text(payload.to_owned()))
                }
                _ => Err(faber_emitter_api::EmitterError::usage(
                    "sealedlirparitytest",
                    "unexpected emitter input variant",
                )),
            }
        }
    }

    static MOCK: LirParityMockEmitter = LirParityMockEmitter {
        sealed_hits: AtomicUsize::new(0),
        document_hits: AtomicUsize::new(0),
    };
    faber_emitter_api::register(&MOCK);

    let dir = tempfile::tempdir().expect("tempdir");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed x ← 42\n    assert x ≡ 42\n}\n";
    let src_path = dir.path().join("lir_parity.fab");
    std::fs::write(&src_path, source).expect("write lir_parity.fab");
    let src_str = src_path.to_str().expect("utf8");

    let prepare_calls = Cell::new(0usize);
    let panic_prepare = |_tier: Tier, _req: &TierInput<'_>| -> Result<String, Failure> {
        prepare_calls.set(prepare_calls.get() + 1);
        Err(Failure::from(
            "prepare hook must not run on sealed LIR path".to_owned(),
        ))
    };
    let doc_prepare = |tier: Tier, req: &TierInput<'_>| -> Result<String, Failure> {
        prepare_calls.set(prepare_calls.get() + 1);
        prepare_canonical_lir_in_process(tier, req)
    };

    // 1. File path: sealed-IR route (`prepare_sealed_lir_program`).
    let sealed_file_out = dir.path().join("sealed_lir_file.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedlirparitytest",
            input: src_str,
            stdin: None,
            output: Some(&sealed_file_out),
            build_dir: None,
            cache: false,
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
            sealed_ir_eligible: true,
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &panic_prepare,
    )
    .expect("sealed LIR file emit");
    assert_eq!(prepare_calls.get(), 0);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 1);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 0);

    // 2. File path: document route via builtin portable LIR service.
    let doc_file_out = dir.path().join("doc_lir_file.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedlirparitytest",
            input: src_str,
            stdin: None,
            output: Some(&doc_file_out),
            build_dir: None,
            cache: false,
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
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &doc_prepare,
    )
    .expect("document LIR file emit");
    assert_eq!(prepare_calls.get(), 1);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 1);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 1);

    let sealed_file_bytes = std::fs::read(&sealed_file_out).expect("read sealed_lir_file.txt");
    let doc_file_bytes = std::fs::read(&doc_file_out).expect("read doc_lir_file.txt");
    let sealed_file_text = std::str::from_utf8(&sealed_file_bytes).expect("utf8 canonical LIR");
    let decoded = radix_lir::sexp::decode_with_header(sealed_file_text)
        .expect("expected valid canonical LIR format 1 header");
    assert_eq!(
        decoded.header.family,
        radix_lir::sexp::WireFamily::Canonical
    );
    assert_eq!(decoded.header.version, 1);
    assert_eq!(
        sealed_file_bytes, doc_file_bytes,
        "sealed-IR LIR file output must be byte-identical to document output"
    );

    // 3. Stdin path: sealed-IR route vs builtin portable LIR service.
    let sealed_stdin_out = dir.path().join("sealed_lir_stdin.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedlirparitytest",
            input: "-",
            stdin: Some(source.as_bytes()),
            output: Some(&sealed_stdin_out),
            build_dir: None,
            cache: false,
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
            sealed_ir_eligible: true,
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &panic_prepare,
    )
    .expect("sealed LIR stdin emit");
    assert_eq!(prepare_calls.get(), 1);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 2);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 1);

    let doc_stdin_out = dir.path().join("doc_lir_stdin.txt");
    emit_with_options(
        EmitRequest {
            target: "sealedlirparitytest",
            input: "-",
            stdin: Some(source.as_bytes()),
            output: Some(&doc_stdin_out),
            build_dir: None,
            cache: false,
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
            destination: super::OutputDestination::SingleFile,
        },
        |_| true,
        &doc_prepare,
    )
    .expect("document LIR stdin emit");
    assert_eq!(prepare_calls.get(), 2);
    assert_eq!(MOCK.sealed_hits.load(Ordering::SeqCst), 2);
    assert_eq!(MOCK.document_hits.load(Ordering::SeqCst), 2);

    assert_eq!(
        std::fs::read(&sealed_stdin_out).expect("read sealed_lir_stdin.txt"),
        std::fs::read(&doc_stdin_out).expect("read doc_lir_stdin.txt"),
        "sealed-IR LIR stdin output must be byte-identical to document output"
    );
}
