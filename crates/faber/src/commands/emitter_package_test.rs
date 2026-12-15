//! External package transport through real compiler preparation.

use super::*;

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn hir_package_transport_preserves_modules_and_import_edges() {
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "hirpackage",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    let capture = dir.path().join("capture");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cp -R \"$2\" '{}' ; echo artifact; fi\n",
        capture.display()
    );
    write_executable(dir.path(), "faber-emit-hirpackage", &script);
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/module-qualified-names");
    let output = dir.path().join("artifact");
    with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            "hirpackage",
            package.to_str().unwrap(),
            None,
            Some(&output),
            None,
            true,
            None,
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap();
    });
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(capture.join("package.json")).unwrap()).unwrap();
    let envelope: radix_hir_fhir::emitter_package::EmitterPackage =
        serde_json::from_value(metadata.clone()).unwrap();
    let loaded = radix_hir_fhir::emitter_package::load_units(&envelope, |name| {
        std::fs::read_to_string(capture.join(name)).map_err(|error| error.to_string())
    })
    .unwrap();
    assert_eq!(loaded.len(), envelope.modules.len());
    assert_eq!(metadata["entry"], "main.fab");
    assert!(metadata["manifest"].as_str().unwrap().contains("[package]"));
    let modules = metadata["modules"].as_array().unwrap();
    assert_eq!(modules.len(), 2);
    let entry = modules.iter().find(|m| m["source"] == "main.fab").unwrap();
    assert!(
        entry["imports"]
            .as_array()
            .unwrap()
            .iter()
            .any(|edge| edge["source"] == "kit.fab")
    );
    for module in modules {
        let document =
            std::fs::read_to_string(capture.join(module["document"].as_str().unwrap())).unwrap();
        let split = radix::module::driver::split_frontmatter(&document).unwrap();
        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
        assert!(split.mir_section().is_none());
        assert!(split.kir_section().is_none());
    }
    assert_eq!(std::fs::read_to_string(output).unwrap(), "artifact\n");
}

#[cfg(all(feature = "hir-fhir", feature = "run", feature = "kir"))]
#[test]
fn hybrid_package_transport_carries_real_device_document() {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-imported-generic");
    let package = faber_cli::package::absolutize_path(&package);
    let config = faber_cli::package::product_locale_base();
    let kir = faber_cli::package::kir_document::emit_documents(&config, &package, "metal").unwrap();
    let transport = crate::commands::emitter_package::prepare(
        package.to_str().unwrap(),
        None,
        true,
        true,
        None,
        Some(kir),
        None,
        None,
        false,
        "test",
        false,
    )
    .unwrap();
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(transport.path().join("package.json")).unwrap())
            .unwrap();
    let device =
        std::fs::read_to_string(transport.path().join(metadata["device"].as_str().unwrap()))
            .unwrap();
    let split = radix::module::driver::split_frontmatter(&device).unwrap();
    let programs =
        radix_kir::program_codec::decode_programs(split.kir_section().unwrap().content).unwrap();
    assert!(!programs.is_empty());
    assert!(programs.iter().all(|(_, target)| target.id.0 == "metal"));
    assert!(split.hir_section().is_none());
    let modules = metadata["modules"].as_array().unwrap();
    assert_eq!(modules.len(), 2);
    for module in modules {
        let text =
            std::fs::read_to_string(transport.path().join(module["document"].as_str().unwrap()))
                .unwrap();
        let split = radix::module::driver::split_frontmatter(&text).unwrap();
        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
        assert!(split.kir_section().is_none());
        assert!(split.mir_section().is_none());
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn hir_package_retains_external_provider_coordinates_and_payload() {
    let work = tempfile::tempdir().unwrap();
    let home = work.path().join("vendor");
    let provider = home.join("pluginfixture8811");
    let consumer = work.path().join("consumer");
    std::fs::create_dir_all(provider.join("src")).unwrap();
    std::fs::create_dir_all(consumer.join("src")).unwrap();
    std::fs::write(provider.join("faber.toml"), "[package]\nname = \"pluginfixture8811\"\nversion = \"0.1.0\"\n[library]\nprovider = \"pluginfixture8811\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n").unwrap();
    std::fs::write(
        provider.join("src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn marker(f32 a, f32 b) → f32 { return (a + b) - a }\n",
    )
    .unwrap();
    std::fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        consumer.join("src/main.fab"),
        "import from \"pluginfixture8811:gradient\" gradient\nmain { print gradient.marker(1.0, 2.0) }\n",
    )
    .unwrap();
    let transport = crate::commands::emitter_package::prepare(
        consumer.to_str().unwrap(),
        Some(&home),
        true,
        false,
        None,
        None,
        None,
        None,
        false,
        "test",
        false,
    )
    .unwrap();
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(transport.path().join("package.json")).unwrap())
            .unwrap();
    let entry = &metadata["modules"][0];
    assert!(
        entry["providers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["provider"] == "pluginfixture8811" && p["module"][0] == "gradient")
    );
    let text = std::fs::read_to_string(transport.path().join(entry["document"].as_str().unwrap()))
        .unwrap();
    let split = radix::module::driver::split_frontmatter(&text).unwrap();
    let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    assert!(!artifact.provider_units.is_empty());

    let config = faber_cli::package::product_locale_base()
        .with_target(radix::module::codegen::Target::HirFhir)
        .with_library_home(home);
    let package = radix::program::analyze::analyze_package(
        &config,
        &consumer,
        &faber_cli::package::faber_analysis_seams(),
    )
    .unwrap();
    let node = &package.nodes[package.entry.as_ref().unwrap()];
    let encode = |widen| {
        radix::services::encode_portable_hir_package_document(
            "src/main.fab",
            &node.analysis,
            &config,
            widen,
        )
        .unwrap()
    };
    let before = encode(false);
    let widened = encode(true);
    let after = encode(false);
    assert_eq!(
        before, after,
        "widening must not mutate shared provider arenas"
    );
    let split = radix::module::driver::split_frontmatter(&widened).unwrap();
    let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    assert!(format!("{:?}", artifact.provider_units).contains("Conversion"));
}

#[cfg(all(unix, feature = "hir-fhir", feature = "run", feature = "kir"))]
#[test]
fn package_dispatch_emits_and_builds_all_requested_routes() {
    let dir = tempfile::tempdir().unwrap();
    for (name, tiers, extra, fixture) in [
        (
            "routehir",
            &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
            r#", "supports_package":true"#,
            "module-literal-text",
        ),
        (
            "routehybrid",
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#,
            ),
            r#", "supports_package":true, "kir_target":"metal""#,
            "kernel-imported-generic",
        ),
    ] {
        let descriptor = caps_json(name, tiers, extra);
        std::fs::write(dir.path().join("caps.json"), descriptor).unwrap();
        write_executable(
            dir.path(),
            &format!("faber-emit-{name}"),
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cp -R \"$2\" \"$MOCK_RECEIVED\"; printf 'artifact'; fi\n",
        );
        let package = faber_cli::package::absolutize_path(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../corpus/product")
                .join(fixture),
        );
        let prepare = |tier: Tier, request: &TierInput<'_>| {
            assert_eq!(tier, Tier::Kir);
            let config = faber_cli::package::product_locale_base();
            faber_cli::package::kir_document::emit_documents(
                &config,
                &package,
                request.kir_profile.unwrap(),
            )
            .map_err(|errors| Failure::from(format!("{errors:?}")))
        };
        for build in [false, true] {
            let capture = dir.path().join(format!("{name}-{build}"));
            let emitted = dir.path().join(format!("{name}.txt"));
            with_mock_env(dir.path(), &capture, None, |_| {
                emit_with_mode(
                    name,
                    package.to_str().unwrap(),
                    None,
                    if build { None } else { Some(&emitted) },
                    if build { Some(dir.path()) } else { None },
                    true,
                    None,
                    Tier::preparation_available,
                    &prepare,
                )
                .unwrap();
            });
            let artifact = if build {
                dir.path().join(format!("{fixture}.x"))
            } else {
                emitted
            };
            assert_eq!(std::fs::read(artifact).unwrap(), b"artifact");
            let metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(capture.join("package.json")).unwrap())
                    .unwrap();
            assert_eq!(metadata["modules"].as_array().unwrap().len(), 2);
            assert_eq!(metadata["device"].is_string(), name == "routehybrid");
        }
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn package_preparation_failure_preserves_existing_output() {
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "brokenpkg",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true"#,
    );
    install_mock_plugin(dir.path(), "brokenpkg", &caps);
    let received = dir.path().join("received");
    let output = dir.path().join("artifact");
    std::fs::write(&output, "previous").unwrap();
    let missing = dir.path().join("missing");
    let failure = with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "brokenpkg",
            missing.to_str().unwrap(),
            None,
            Some(&output),
            None,
            true,
            None,
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert_eq!(failure.status, faber_cli::exit_status::NO_INPUT);
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "previous");
    assert!(!received.exists());

    let package = dir.path().join("invalid");
    std::fs::create_dir(&package).unwrap();
    std::fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"invalid\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        package.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { print undefined_name }\n",
    )
    .unwrap();
    let failure = with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "brokenpkg",
            package.to_str().unwrap(),
            None,
            Some(&output),
            None,
            true,
            None,
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert_eq!(failure.status, faber_cli::exit_status::DATA_ERROR);
    assert_eq!(std::fs::read_to_string(output).unwrap(), "previous");
    assert!(!received.exists());
}

#[cfg(all(unix, feature = "run"))]
#[test]
fn mir_package_dispatch_transports_validated_units() {
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "mirpkg",
        &schema_fixture(r#"{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true"#,
    );
    let parsed: Capabilities = serde_json::from_str(&caps).unwrap();
    assert!(parsed.supports_package_dispatch());
    assert!(parsed.supports_build_dispatch());
    assert!(parsed.supports_single_dispatch());
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    write_executable(
        dir.path(),
        "faber-emit-mirpkg",
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else test -z \"$(cat)\" && cp -R \"$2\" \"$MOCK_RECEIVED\" && printf artifact; fi\n",
    );
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/module-literal-text");
    let received = dir.path().join("received");
    let output = dir.path().join("artifact");
    std::fs::write(&output, "previous").unwrap();
    with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "mirpkg",
            package.to_str().unwrap(),
            None,
            Some(&output),
            None,
            true,
            None,
            Tier::preparation_available,
            &|_, _| panic!("MIR packages must not use single-tier preparation"),
        )
        .unwrap();
    });
    assert_eq!(std::fs::read_to_string(output).unwrap(), "artifact");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(received.join("package.json")).unwrap()).unwrap();
    let modules = metadata["modules"].as_array().unwrap();
    assert_eq!(modules.len(), 2);
    assert_eq!(metadata["entry"], "main.fab");
    assert!(metadata["device"].is_null());
    let mut decoded = std::collections::BTreeMap::new();
    for module in modules {
        let name = module["document"].as_str().unwrap();
        let text = std::fs::read_to_string(received.join(name)).unwrap();
        let split = radix::module::driver::split_frontmatter(&text).unwrap();
        assert!(split.hir_section().is_none());
        assert!(split.kir_section().is_none());
        decoded.insert(
            name,
            radix_mir::sexp::serde_codec::decode_self_contained(
                split.mir_section().unwrap().content,
            )
            .unwrap(),
        );
    }
    let main = modules
        .iter()
        .find(|module| module["source"] == "main.fab")
        .unwrap();
    let sibling = modules
        .iter()
        .find(|module| module["source"] == "words.fab")
        .unwrap();
    let links = main["mir_links"].as_object().unwrap();
    assert_eq!(links.len(), 2);
    for link in links.values() {
        assert_eq!(link["document"], sibling["document"]);
        let id = radix_mir::MirFunctionId(link["function"].as_u64().unwrap().try_into().unwrap());
        let body = decoded[link["document"].as_str().unwrap()]
            .function_by_id(id)
            .unwrap();
        assert_eq!(
            u64::from(body.source.unwrap().0),
            link["definition"].as_u64().unwrap()
        );
    }
}

#[cfg(all(unix, feature = "run"))]
#[test]
fn mir_package_build_cannot_replace_a_sibling_source() {
    let dir = tempfile::tempdir().unwrap();
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/module-literal-text");
    let package = dir.path().join("words");
    std::fs::create_dir(&package).unwrap();
    for file in ["main.fab", "words.fab", "faber.toml"] {
        std::fs::copy(fixtures.join(file), package.join(file)).unwrap();
    }
    let descriptor = schema_fixture(
        r#"{"target":"siblingcollision","protocol_version":1,"input_tiers":[{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE}],"supports_package":true,"supports_build":true,"output_extension":"fab"}"#,
    );
    install_mock_plugin(dir.path(), "siblingcollision", &descriptor);
    let received = dir.path().join("received");
    let failure = with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "siblingcollision",
            package.to_str().unwrap(),
            None,
            None,
            Some(&package),
            true,
            None,
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert_eq!(failure.status, faber_cli::exit_status::CANT_CREATE);
    assert!(failure.contains("overwrite the input"));
    assert!(!received.exists());
    assert_eq!(
        std::fs::read(package.join("words.fab")).unwrap(),
        std::fs::read(fixtures.join("words.fab")).unwrap()
    );
}

#[cfg(all(unix, feature = "run", feature = "kir"))]
#[test]
fn cli_operand_emits_nvptx_kir_to_external_cuda() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        include_str!("../../../radix-program/tests/fixtures/kir-cli-operand.fab"),
    )
    .unwrap();
    let config = faber_cli::package::product_locale_base();
    let document = faber_cli::package::kir_document::emit_documents(&config, &entry, "nvptx-sm80")
        .expect("KIR emission without runtime operands");
    let split = radix::module::driver::split_frontmatter(&document).unwrap();
    let programs =
        radix_kir::program_codec::decode_programs(split.kir_section().unwrap().content).unwrap();
    assert!(!programs.is_empty());
    assert!(
        programs
            .iter()
            .all(|(_, target)| target.id.0 == "nvptx-sm80")
    );
    assert!(
        programs
            .iter()
            .any(|(program, _)| !program.stages.is_empty())
    );

    let descriptor = caps_json(
        "cuda",
        &schema_fixture(r#"{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#),
        r#", "kir_target":"nvptx-sm80""#,
    );
    let prepare = |tier: Tier, request: &TierInput<'_>| {
        assert_eq!(tier, Tier::Kir);
        faber_cli::package::kir_document::emit_documents(
            &config,
            &entry,
            request.kir_profile.unwrap(),
        )
        .map_err(|errors| Failure::from(format!("{errors:?}")))
    };
    let received = run_mock_emit(dir.path(), "cuda", &descriptor, &prepare, None)
        .expect("external CUDA emission");
    let split = radix::module::driver::split_frontmatter(&received).unwrap();
    let received_programs =
        radix_kir::program_codec::decode_programs(split.kir_section().unwrap().content).unwrap();
    assert_eq!(
        radix_kir::program_codec::encode_programs(&received_programs).unwrap(),
        radix_kir::program_codec::encode_programs(&programs).unwrap()
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn entryless_library_requires_opt_in_and_uses_library_artifact_extension() {
    let dir = tempfile::tempdir().unwrap();
    let package = dir.path().join("library");
    std::fs::create_dir_all(package.join("src")).unwrap();
    std::fs::write(package.join("faber.toml"), "[package]\nname = \"sample\"\n[library]\nprovider = \"sample\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n").unwrap();
    std::fs::write(package.join("src/kit.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule kit\n@ public\nfn value() → int { return 1 }\n").unwrap();
    let tiers = schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#);
    let capture = dir.path().join("capture");
    let output_dir = dir.path().join("out");
    let received = dir.path().join("unused");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in capabilities) cat \"$MOCK_CAPS\";; build) cp -R \"$2\" '{}' ; printf artifact;; *) exit 2;; esac\n",
        capture.display()
    );
    write_executable(dir.path(), "faber-emit-libtest", &script);
    for (extra, success) in [
        (r#", "supports_package":true"#, false),
        (
            r#", "supports_package":true, "distinct_build_verb":true, "library_output_extension":"rlib""#,
            true,
        ),
    ] {
        std::fs::write(
            dir.path().join("caps.json"),
            caps_json("libtest", &tiers, extra),
        )
        .unwrap();
        let result = with_mock_env(dir.path(), &received, None, |_| {
            emit_with_mode(
                "libtest",
                package.to_str().unwrap(),
                None,
                None,
                Some(&output_dir),
                true,
                None,
                Tier::preparation_available,
                &canned_prepare,
            )
        });
        assert_eq!(result.is_ok(), success, "{result:?}");
        if !success {
            assert!(!output_dir.exists());
        }
    }
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(capture.join("package.json")).unwrap()).unwrap();
    assert!(metadata["entry"].is_null());
    assert_eq!(metadata["modules"].as_array().unwrap().len(), 1);
    assert_eq!(
        std::fs::read(output_dir.join("library.rlib")).unwrap(),
        b"artifact"
    );
}
