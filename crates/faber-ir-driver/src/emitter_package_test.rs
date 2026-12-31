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
    let transport = crate::emitter_package::prepare(
        package.to_str().unwrap(),
        None,
        true,
        true,
        false,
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
    let transport = crate::emitter_package::prepare(
        consumer.to_str().unwrap(),
        Some(&home),
        true,
        false,
        false,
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
        include_str!("../../radix-program/tests/fixtures/kir-cli-operand.fab"),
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
    std::fs::write(package.join("src/kit.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule kit\n@ public\nfn value() → signed { return 1 }\n").unwrap();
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

#[cfg(all(unix, feature = "hir-fhir"))]
#[derive(Debug, Clone, Copy)]
pub(super) struct DiamondFixtureParams {
    pub(super) fan_out: usize,
    pub(super) cross_links: usize,
    pub(super) body_lines: usize,
}

#[cfg(all(unix, feature = "hir-fhir"))]
struct DiamondFixture {
    _root: tempfile::TempDir,
    vendor_home: PathBuf,
    consumer_dir: PathBuf,
    source_lines: usize,
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[derive(Debug, Clone)]
struct DiamondTransportStats {
    fan_out: usize,
    cross_links: usize,
    body_lines: usize,
    source_lines: usize,
    local_module_count: usize,
    local_edge_count: usize,
    document_count: usize,
    total_document_bytes: usize,
    package_json_bytes: usize,
    largest_document_name: String,
    largest_document_bytes: usize,
    direct_embedded_providers: usize,
    total_embedded_providers: usize,
    failed_embedded_providers: usize,
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn diamond_body_helper(stem: &str, seed: usize, body_lines: usize) -> (String, usize) {
    if body_lines == 0 {
        return (String::new(), 0);
    }
    let mut text = format!("\nfn {stem}_work(signed x) → signed {{\n    mut signed acc ← x\n");
    for step in 0..body_lines {
        let delta = ((seed + step) % 7) + 1;
        text.push_str(&format!("    acc ← acc + ({delta} - {delta})\n"));
    }
    text.push_str("    return acc\n}\n");
    (text, body_lines)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_leaf_base(x: i64) -> i64 {
    x + 11
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_core_util() -> i64 {
    201 + expected_leaf_base(0)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_extlib_tag() -> i64 {
    7001
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_alt_util() -> i64 {
    307 + expected_leaf_base(0) + expected_extlib_tag()
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_helper_val(branch: usize) -> i64 {
    500 + (branch as i64 * 13) + expected_leaf_base(0)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_branch_tag(branch: usize) -> i64 {
    1000 + (branch as i64 * 17)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_branch_eval(branch: usize, cross_links: usize) -> i64 {
    let mut total = expected_branch_tag(branch)
        + expected_leaf_base(branch as i64)
        + 13
        + expected_core_util()
        + expected_alt_util()
        + expected_helper_val(branch)
        + expected_extlib_tag();
    for prev in branch.saturating_sub(cross_links)..branch {
        total += expected_branch_tag(prev);
    }
    total
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn expected_diamond_checksum(params: DiamondFixtureParams) -> i64 {
    let mut total = expected_leaf_base(1)
        + expected_leaf_base(2)
        + expected_core_util()
        + expected_alt_util()
        + expected_extlib_tag();
    for branch in 0..params.fan_out {
        total += expected_branch_eval(branch, params.cross_links);
    }
    total
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn generate_shared_import_diamond(params: DiamondFixtureParams) -> DiamondFixture {
    assert!(params.fan_out >= 2, "diamond fixture requires fan_out >= 2");
    let root = tempfile::tempdir().unwrap();
    let vendor_home = root.path().join("vendor");
    let extlib_dir = vendor_home.join("extlib");
    let consumer_dir = root.path().join("consumer");
    std::fs::create_dir_all(extlib_dir.join("src")).unwrap();
    std::fs::create_dir_all(consumer_dir.join("src/core")).unwrap();
    std::fs::create_dir_all(consumer_dir.join("src/alt")).unwrap();
    let mut source_lines = 0usize;
    let write_counted = |path: PathBuf, content: String, lines: &mut usize| {
        *lines += content.lines().count();
        std::fs::write(path, content).unwrap();
    };

    write_counted(
        extlib_dir.join("faber.toml"),
        "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"extlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n".to_owned(),
        &mut source_lines,
    );
    write_counted(
        extlib_dir.join("src/badge.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn tag() → signed {\n    return 7001\n}\n"
            .to_owned(),
        &mut source_lines,
    );

    write_counted(
        consumer_dir.join("faber.toml"),
        "[package]\nname = \"shared-import-diamond\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[paths.templates]\ncore = \"src/core\"\nalt = \"src/alt\"\nmid = \"src/mid\"\n\n[locale]\nlocale = \"en\"\n".to_owned(),
        &mut source_lines,
    );

    let (leaf_extra, has_leaf_extra) = diamond_body_helper("leaf", 1, params.body_lines);
    let leaf_call = if has_leaf_extra > 0 {
        "leaf_work(x)"
    } else {
        "x"
    };
    write_counted(
        consumer_dir.join("src/core/leaf.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule leaf\n{leaf_extra}\n@ public\nfn leaf_base(signed x) → signed {{\n    return {leaf_call} + 11\n}}\n\n@ public\nfn leaf_sel() → signed {{\n    return 13\n}}\n"
        ),
        &mut source_lines,
    );

    let (core_util_extra, has_core_util_extra) =
        diamond_body_helper("core_util", 2, params.body_lines);
    let core_util_call = if has_core_util_extra > 0 {
        "core_util_work(0) + "
    } else {
        ""
    };
    write_counted(
        consumer_dir.join("src/core/util.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\nimport from \"./leaf\" let core_leaf\n{core_util_extra}\n@ public\nfn code() → signed {{\n    return {core_util_call}201 + core_leaf.leaf_base(0)\n}}\n"
        ),
        &mut source_lines,
    );

    let (alt_util_extra, has_alt_util_extra) =
        diamond_body_helper("alt_util", 3, params.body_lines);
    let alt_util_call = if has_alt_util_extra > 0 {
        "alt_util_work(0) + "
    } else {
        ""
    };
    write_counted(
        consumer_dir.join("src/alt/util.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\nimport from \"§core/leaf\" let alt_leaf\nimport from \"extlib:badge\" let ext_badge\n{alt_util_extra}\n@ public\nfn code() → signed {{\n    return {alt_util_call}307 + alt_leaf.leaf_base(0) + ext_badge.tag()\n}}\n"
        ),
        &mut source_lines,
    );

    let mut main_imports = vec![
        "import from \"norma:console\"".to_owned(),
        "import from \"§core/leaf\" let tpl_leaf".to_owned(),
        "import from \"./core/leaf\" let rel_leaf".to_owned(),
        "import from \"./core/util\" let core_util".to_owned(),
        "import from \"./alt/util\" let alt_util".to_owned(),
        "import from \"extlib:badge\" let ext_badge".to_owned(),
    ];
    let mut main_terms = vec![
        "tpl_leaf.leaf_base(1)".to_owned(),
        "rel_leaf.leaf_base(2)".to_owned(),
        "core_util.code()".to_owned(),
        "alt_util.code()".to_owned(),
        "ext_badge.tag()".to_owned(),
    ];

    for branch in 0..params.fan_out {
        let branch_dir = consumer_dir.join(format!("src/mid/branch_{branch}"));
        std::fs::create_dir_all(&branch_dir).unwrap();
        let helper_val = 500 + (branch * 13);
        let (helper_extra, has_helper_extra) =
            diamond_body_helper("helper", 10 + branch, params.body_lines);
        let helper_call = if has_helper_extra > 0 {
            "helper_work(0) + "
        } else {
            ""
        };
        write_counted(
            branch_dir.join("helper.fab"),
            format!(
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\nimport from \"§core/leaf\" let helper_leaf\n{helper_extra}\n@ public\nfn helper_val() → signed {{\n    return {helper_call}{helper_val} + helper_leaf.leaf_base(0)\n}}\n"
            ),
            &mut source_lines,
        );

        let mut node_imports = vec![
            "import from \"§core/leaf\" let core_leaf".to_owned(),
            "import from \"§core/leaf\" let { leaf_sel }".to_owned(),
            "import from \"§core/util\" let core_util".to_owned(),
            "import from \"§alt/util\" let alt_util".to_owned(),
            "import from \"./helper\" let local_helper".to_owned(),
            "import from \"extlib:badge\" let ext_badge".to_owned(),
        ];
        let tag = 1000 + (branch * 17);
        let (node_extra, has_node_extra) =
            diamond_body_helper("node", 100 + branch, params.body_lines);
        let node_call = if has_node_extra > 0 {
            "node_work(0) + "
        } else {
            ""
        };
        let mut node_terms = vec![
            format!("{node_call}branch_tag()"),
            format!("core_leaf.leaf_base({branch})"),
            "leaf_sel()".to_owned(),
            "core_util.code()".to_owned(),
            "alt_util.code()".to_owned(),
            "local_helper.helper_val()".to_owned(),
            "ext_badge.tag()".to_owned(),
        ];
        for prev in branch.saturating_sub(params.cross_links)..branch {
            node_imports.push(format!(
                "import from \"§mid/branch_{prev}/node\" let prev_{prev}"
            ));
            node_terms.push(format!("prev_{prev}.branch_tag()"));
        }
        write_counted(
            branch_dir.join("node.fab"),
            format!(
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule node\n\n{}\n{node_extra}\n@ public\nfn branch_tag() → signed {{\n    return {tag}\n}}\n\n@ public\nfn eval() → signed {{\n    return {}\n}}\n",
                node_imports.join("\n"),
                node_terms.join(" + ")
            ),
            &mut source_lines,
        );
        main_imports.push(format!(
            "import from \"./mid/branch_{branch}/node\" let branch_{branch}"
        ));
        main_terms.push(format!("branch_{branch}.eval()"));
    }

    write_counted(
        consumer_dir.join("src/main.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}\n\nmain {{\n    let signed total ← {}\n    console.out ⇇ \"§\\n\"(total)\n}}\n",
            main_imports.join("\n"),
            main_terms.join(" + ")
        ),
        &mut source_lines,
    );

    DiamondFixture {
        _root: root,
        vendor_home,
        consumer_dir,
        source_lines,
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn count_embedded_providers(
    entries: &std::collections::BTreeMap<
        String,
        radix_hir_fhir::artifact::ProviderCarriageEntryWire,
    >,
) -> (usize, usize) {
    let mut total = 0usize;
    let mut failed = 0usize;
    for entry in entries.values() {
        total += 1;
        match entry {
            radix_hir_fhir::artifact::ProviderCarriageEntryWire::Unit(unit) => {
                let (nested_total, nested_failed) = count_embedded_providers(&unit.nested);
                total += nested_total;
                failed += nested_failed;
            }
            radix_hir_fhir::artifact::ProviderCarriageEntryWire::Failed { .. } => {
                failed += 1;
            }
        }
    }
    (total, failed)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn capture_hir_package_transport(
    fixture: &DiamondFixture,
    params: DiamondFixtureParams,
) -> (
    tempfile::TempDir,
    PathBuf,
    radix_hir_fhir::emitter_package::EmitterPackage,
    DiamondTransportStats,
) {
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
    let output = dir.path().join("artifact");
    with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            "hirpackage",
            fixture.consumer_dir.to_str().unwrap(),
            None,
            Some(&output),
            None,
            true,
            Some(&fixture.vendor_home),
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap();
    });
    let package_json_bytes_vec = std::fs::read(capture.join("package.json")).unwrap();
    let package_json_bytes = package_json_bytes_vec.len();
    let envelope: radix_hir_fhir::emitter_package::EmitterPackage =
        serde_json::from_slice(&package_json_bytes_vec).unwrap();
    envelope.validate().unwrap();
    let loaded = radix_hir_fhir::emitter_package::load_units(&envelope, |name| {
        std::fs::read_to_string(capture.join(name)).map_err(|error| error.to_string())
    })
    .unwrap();
    assert_eq!(loaded.len(), envelope.modules.len());

    let mut total_document_bytes = 0usize;
    let mut largest_document_name = String::new();
    let mut largest_document_bytes = 0usize;
    let mut direct_embedded_providers = 0usize;
    let mut total_embedded_providers = 0usize;
    let mut failed_embedded_providers = 0usize;
    let mut local_edge_count = 0usize;

    for module in &envelope.modules {
        local_edge_count += module.imports.len();
        let text = std::fs::read_to_string(capture.join(&module.document)).unwrap();
        let bytes = text.len();
        total_document_bytes += bytes;
        if bytes > largest_document_bytes {
            largest_document_bytes = bytes;
            largest_document_name = format!("{} ({})", module.document, module.source);
        }
        let split = radix::module::driver::split_frontmatter(&text).unwrap();
        assert!(split.mir_section().is_none());
        assert!(split.kir_section().is_none());
        let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
        direct_embedded_providers += artifact.provider_units.len();
        let (nested_total, nested_failed) = count_embedded_providers(&artifact.provider_units);
        total_embedded_providers += nested_total;
        failed_embedded_providers += nested_failed;
    }

    let stats = DiamondTransportStats {
        fan_out: params.fan_out,
        cross_links: params.cross_links,
        body_lines: params.body_lines,
        source_lines: fixture.source_lines,
        local_module_count: envelope.modules.len(),
        local_edge_count,
        document_count: envelope.modules.len(),
        total_document_bytes,
        package_json_bytes,
        largest_document_name,
        largest_document_bytes,
        direct_embedded_providers,
        total_embedded_providers,
        failed_embedded_providers,
    };
    (dir, capture, envelope, stats)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn assert_diamond_edge_targets(
    capture: &Path,
    envelope: &radix_hir_fhir::emitter_package::EmitterPackage,
    params: DiamondFixtureParams,
) {
    assert_eq!(envelope.entry.as_deref(), Some("src/main.fab"));
    let expected_modules = 4 + params.fan_out * 2;
    assert_eq!(envelope.modules.len(), expected_modules);

    let by_source: std::collections::BTreeMap<
        &str,
        &radix_hir_fhir::emitter_package::EmitterModule,
    > = envelope
        .modules
        .iter()
        .map(|module| (module.source.as_str(), module))
        .collect();

    assert!(
        !by_source
            .keys()
            .any(|source| source.contains("extlib") || source.ends_with("badge.fab")),
        "library provider must have no standalone local document"
    );

    let edge_map = |source: &str| -> std::collections::BTreeMap<&str, &str> {
        by_source[source]
            .imports
            .iter()
            .map(|edge| (edge.binding.as_str(), edge.source.as_str()))
            .collect()
    };

    assert_eq!(
        edge_map("src/core/util.fab").get("core_leaf"),
        Some(&"src/core/leaf.fab")
    );
    assert_eq!(
        edge_map("src/alt/util.fab").get("alt_leaf"),
        Some(&"src/core/leaf.fab")
    );

    let alt_util = by_source["src/alt/util.fab"];
    assert!(
        alt_util
            .providers
            .iter()
            .any(|p| p.provider == "extlib" && p.module == ["badge"])
    );

    let main_edges = edge_map("src/main.fab");
    assert_eq!(main_edges.get("tpl_leaf"), Some(&"src/core/leaf.fab"));
    assert_eq!(main_edges.get("rel_leaf"), Some(&"src/core/leaf.fab"));
    assert_eq!(main_edges.get("core_util"), Some(&"src/core/util.fab"));
    assert_eq!(main_edges.get("alt_util"), Some(&"src/alt/util.fab"));
    assert_ne!(main_edges["core_util"], main_edges["alt_util"]);
    assert!(
        by_source["src/main.fab"]
            .providers
            .iter()
            .any(|p| p.provider == "extlib" && p.module == ["badge"])
    );

    for branch in 0..params.fan_out {
        let helper_source = format!("src/mid/branch_{branch}/helper.fab");
        let helper_edges = edge_map(&helper_source);
        assert_eq!(helper_edges.get("helper_leaf"), Some(&"src/core/leaf.fab"));
        let node_source = format!("src/mid/branch_{branch}/node.fab");
        let node_edges = edge_map(&node_source);
        assert_eq!(node_edges.get("core_leaf"), Some(&"src/core/leaf.fab"));
        assert_eq!(node_edges.get("§core/leaf"), Some(&"src/core/leaf.fab"));
        assert_eq!(node_edges.get("core_util"), Some(&"src/core/util.fab"));
        assert_eq!(node_edges.get("alt_util"), Some(&"src/alt/util.fab"));
        assert_eq!(
            node_edges.get("local_helper"),
            Some(&helper_source.as_str()),
            "equal spelling ./helper must resolve per parent"
        );
        for prev in branch.saturating_sub(params.cross_links)..branch {
            let prev_binding = format!("prev_{prev}");
            let prev_source = format!("src/mid/branch_{prev}/node.fab");
            assert_eq!(
                node_edges.get(prev_binding.as_str()),
                Some(&prev_source.as_str())
            );
        }
        assert_eq!(
            main_edges.get(format!("branch_{branch}").as_str()),
            Some(&node_source.as_str())
        );
        assert!(
            by_source[node_source.as_str()]
                .providers
                .iter()
                .any(|p| p.provider == "extlib" && p.module == ["badge"])
        );
    }

    let main_text =
        std::fs::read_to_string(capture.join(&by_source["src/main.fab"].document)).unwrap();
    let split = radix::module::driver::split_frontmatter(&main_text).unwrap();
    let main_artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    assert!(
        main_artifact
            .provider_units
            .keys()
            .any(|key| key.contains("extlib") && key.contains("badge")),
        "library provider payload must remain embedded in consumer HIR"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn format_diamond_stats(stats: &DiamondTransportStats) -> String {
    format!(
        "fan_out={} cross_links={} body_lines={} source_lines={} modules={} local_edges={} docs={} total_doc_bytes={} package_json_bytes={} largest_doc={} ({} bytes) direct_providers={} total_providers={} failed_providers={}",
        stats.fan_out,
        stats.cross_links,
        stats.body_lines,
        stats.source_lines,
        stats.local_module_count,
        stats.local_edge_count,
        stats.document_count,
        stats.total_document_bytes,
        stats.package_json_bytes,
        stats.largest_document_name,
        stats.largest_document_bytes,
        stats.direct_embedded_providers,
        stats.total_embedded_providers,
        stats.failed_embedded_providers,
    )
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn shared_import_diamond_transport_and_expansion() {
    let mut reports = Vec::new();
    for fan_out in [2usize, 4usize] {
        let params = DiamondFixtureParams {
            fan_out,
            cross_links: 0,
            body_lines: 0,
        };
        let fixture = generate_shared_import_diamond(params);
        let (_dir, capture, envelope, stats) = capture_hir_package_transport(&fixture, params);
        assert_diamond_edge_targets(&capture, &envelope, params);
        assert_eq!(stats.failed_embedded_providers, 0);
        println!("DIAMOND_STATS {}", format_diamond_stats(&stats));
        reports.push(stats);
    }
    assert!(reports[1].document_count > reports[0].document_count);
    assert!(reports[1].total_document_bytes > reports[0].total_document_bytes);
    assert!(reports[1].total_embedded_providers > reports[0].total_embedded_providers);
}

fn faber_binary() -> PathBuf {
    if let Ok(path) = std::env::var("CARGO_BIN_EXE_faber-bare") {
        return PathBuf::from(path);
    }
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BUILT.get_or_init(build_faber_binary).clone()
}

fn build_faber_binary() -> PathBuf {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut build = std::process::Command::new(cargo);
    build
        .args(["build", "--quiet", "-p", "faber", "--bin", "faber-bare"])
        .current_dir(env!("CARGO_MANIFEST_DIR"));
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    let status = build
        .status()
        .expect("spawn `cargo build -p faber --bin faber-bare`");
    assert!(
        status.success(),
        "`cargo build -p faber --bin faber-bare` failed; CLI-spawning tests need a fresh binary"
    );

    // The binary sits beside `deps/` of the running test executable (this
    // honors CARGO_TARGET_DIR, --target-dir, target-triple, and shared-target layouts).
    let exe = std::env::current_exe().expect("current test executable");
    let profile_dir = exe
        .parent()
        .and_then(Path::parent)
        .expect("test executable lives under <target>/<profile>/deps");
    let binary = profile_dir.join(if cfg!(windows) {
        "faber-bare.exe"
    } else {
        "faber-bare"
    });
    assert!(
        binary.is_file(),
        "built faber binary not found at {}",
        binary.display()
    );
    binary
}

#[cfg(all(unix, feature = "hir-fhir", feature = "run"))]
#[test]
fn shared_import_diamond_returns_distinctive_values() {
    let params = DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    };
    let fixture = generate_shared_import_diamond(params);
    let output = std::process::Command::new(faber_binary())
        .args([
            "run",
            "--library-home",
            fixture.vendor_home.to_str().unwrap(),
            fixture.consumer_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run shared-import diamond package");
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = expected_diamond_checksum(params).to_string();
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), expected);
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
#[ignore = "local profile: larger shared-import diamond measurement"]
fn shared_import_diamond_local_profile_report() {
    let parse_env = |name: &str, default: usize| -> usize {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(default)
    };
    let params = DiamondFixtureParams {
        fan_out: parse_env("FABER_DIAMOND_FAN_OUT", 12),
        cross_links: parse_env("FABER_DIAMOND_CROSS_LINKS", 0),
        body_lines: parse_env("FABER_DIAMOND_BODY_LINES", 40),
    };
    let fixture = generate_shared_import_diamond(params);
    let start = std::time::Instant::now();
    let (_dir, capture, envelope, stats) = capture_hir_package_transport(&fixture, params);
    let elapsed = start.elapsed();
    assert_diamond_edge_targets(&capture, &envelope, params);
    assert_eq!(stats.failed_embedded_providers, 0);
    println!(
        "DIAMOND_LOCAL_PROFILE {} elapsed_ms={}",
        format_diamond_stats(&stats),
        elapsed.as_millis()
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn analyze_diamond_package(fixture: &DiamondFixture) -> radix::program::analyze::AnalyzedProgram {
    let input = faber_cli::package::absolutize_path(&fixture.consumer_dir);
    let config = faber_cli::package::apply_manifest_check_budgets(
        faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir),
        &input,
        None,
        None,
    )
    .with_library_home(faber_cli::package::absolutize_path(&fixture.vendor_home));
    let (package, _cache) = radix::program::analyze::analyze_package_retaining_library_cache(
        &config,
        &input,
        &faber_cli::package::faber_analysis_seams(),
    )
    .unwrap();
    package
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn select_local_provider_edges_maps_diamond_relative_template_selective_and_library() {
    use crate::emitter_package::{RetainedProviderReason, select_local_provider_edges};

    let params = DiamondFixtureParams {
        fan_out: 3,
        cross_links: 1,
        body_lines: 0,
    };
    let fixture = generate_shared_import_diamond(params);
    let package = analyze_diamond_package(&fixture);
    let selection = select_local_provider_edges(&package).unwrap();

    let expected_nodes = 4 + params.fan_out * 2;
    assert_eq!(selection.stats().nodes_visited, expected_nodes);

    // main.fab maps both relative and template spellings to src/core/leaf.fab.
    assert_eq!(
        selection.target_for("src/main.fab", "./core/leaf"),
        Some("src/core/leaf.fab")
    );
    assert_eq!(
        selection.target_for("src/main.fab", "§core/leaf"),
        Some("src/core/leaf.fab")
    );
    let leaf_spellings = selection
        .spellings_for("src/main.fab", "src/core/leaf.fab")
        .unwrap();
    assert_eq!(
        leaf_spellings,
        &std::collections::BTreeSet::from(["./core/leaf".to_owned(), "§core/leaf".to_owned()])
    );

    // Distinct targets sharing basename `util.fab` stay distinct.
    assert_eq!(
        selection.target_for("src/main.fab", "./core/util"),
        Some("src/core/util.fab")
    );
    assert_eq!(
        selection.target_for("src/main.fab", "./alt/util"),
        Some("src/alt/util.fab")
    );

    // Shared utilities resolve their own local edges.
    assert_eq!(
        selection.target_for("src/core/util.fab", "./leaf"),
        Some("src/core/leaf.fab")
    );
    assert_eq!(
        selection.target_for("src/alt/util.fab", "§core/leaf"),
        Some("src/core/leaf.fab")
    );

    // Library-only providers remain retained in every importer.
    assert_eq!(selection.target_for("src/main.fab", "extlib:badge"), None);
    assert_eq!(
        selection.retained_reason("src/main.fab", "extlib:badge"),
        Some(&RetainedProviderReason::LibraryOnly)
    );
    assert_eq!(selection.target_for("src/main.fab", "norma:console"), None);
    assert_eq!(
        selection.retained_reason("src/main.fab", "norma:console"),
        Some(&RetainedProviderReason::LibraryOnly)
    );
    assert_eq!(
        selection.retained_reason("src/alt/util.fab", "extlib:badge"),
        Some(&RetainedProviderReason::LibraryOnly)
    );

    // Equal raw spelling `./helper` under distinct parents maps to distinct targets.
    for branch in 0..params.fan_out {
        let node_source = format!("src/mid/branch_{branch}/node.fab");
        let helper_source = format!("src/mid/branch_{branch}/helper.fab");
        assert_eq!(
            selection.target_for(&node_source, "./helper"),
            Some(helper_source.as_str())
        );
        assert_eq!(
            selection.target_for(&node_source, "§core/leaf"),
            Some("src/core/leaf.fab")
        );
        assert_eq!(
            selection.target_for(&node_source, "§core/util"),
            Some("src/core/util.fab")
        );
        assert_eq!(
            selection.target_for(&node_source, "§alt/util"),
            Some("src/alt/util.fab")
        );
        assert_eq!(
            selection.target_for(&helper_source, "§core/leaf"),
            Some("src/core/leaf.fab")
        );
        assert_eq!(
            selection.retained_reason(&node_source, "extlib:badge"),
            Some(&RetainedProviderReason::LibraryOnly)
        );
        assert!(
            !selection
                .omittable_spellings(&node_source)
                .unwrap()
                .contains_key("extlib:badge")
        );
        assert_eq!(
            selection.target_for("src/main.fab", &format!("./mid/branch_{branch}/node")),
            Some(node_source.as_str())
        );
        for prev in branch.saturating_sub(params.cross_links)..branch {
            let prev_source = format!("src/mid/branch_{prev}/node.fab");
            assert_eq!(
                selection.target_for(&node_source, &format!("§mid/branch_{prev}/node")),
                Some(prev_source.as_str())
            );
        }
    }

    // No library-only target ever appears in eligible_edges.
    assert!(selection.eligible_edges().keys().all(|key| {
        !key.target.contains("extlib")
            && !key.target.ends_with("badge.fab")
            && !key.target.contains("norma")
    }));
    assert_eq!(selection.retained().len(), selection.stats().retained_count);
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn select_local_provider_edges_retains_failures_missing_unproved_and_ambiguous() {
    use crate::emitter_package::{RetainedProviderReason, select_local_provider_edges};
    use radix::module::driver::{CarriedProviderUnit, ProviderUnitView};

    let params = DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    };
    let fixture = generate_shared_import_diamond(params);
    let base = analyze_diamond_package(&fixture);
    let clone_graph_without = |program: &radix::program::analyze::AnalyzedProgram,
                               drop_from: &radix::program::analyze::ModuleId,
                               drop_binding: &str| {
        let mut graph = radix::program::analyze::ModuleGraph::default();
        for id in program.nodes.keys() {
            for (binding, target) in program.imports.local_edges(id) {
                if id == drop_from && binding == drop_binding {
                    continue;
                }
                graph.insert_local(id.clone(), binding.clone(), target.clone());
            }
        }
        graph
    };

    let main_id = base.entry.clone().unwrap();
    let branch_0_id = base
        .nodes
        .iter()
        .find(|(_, node)| node.path.ends_with("src/mid/branch_0/node.fab"))
        .map(|(id, _)| id.clone())
        .unwrap();
    let core_util_id = base
        .nodes
        .iter()
        .find(|(_, node)| node.path.ends_with("src/core/util.fab"))
        .map(|(id, _)| id.clone())
        .unwrap();
    let alt_util_id = base
        .nodes
        .iter()
        .find(|(_, node)| node.path.ends_with("src/alt/util.fab"))
        .map(|(id, _)| id.clone())
        .unwrap();

    // 1. Failed carriage for `./helper` in branch_0 does not affect branch_1.
    let mut failed_pkg = analyze_diamond_package(&fixture);
    failed_pkg
        .nodes
        .get_mut(&branch_0_id)
        .unwrap()
        .analysis
        .provider_units
        .insert(
            "./helper",
            CarriedProviderUnit::Failed {
                message: "simulated provider failure".to_owned(),
            },
        );
    let failed_sel = select_local_provider_edges(&failed_pkg).unwrap();
    assert_eq!(
        failed_sel.target_for("src/mid/branch_0/node.fab", "./helper"),
        None
    );
    assert_eq!(
        failed_sel.retained_reason("src/mid/branch_0/node.fab", "./helper"),
        Some(&RetainedProviderReason::Failed)
    );
    assert_eq!(
        failed_sel.target_for("src/mid/branch_1/node.fab", "./helper"),
        Some("src/mid/branch_1/helper.fab")
    );

    // 2. Missing carriage retains the edge instead of omitting it.
    let mut missing_carriage_pkg = analyze_diamond_package(&fixture);
    let mut trimmed = ProviderUnitView::default();
    let original_main = &base.nodes[&main_id].analysis.provider_units;
    for spelling in [
        "./core/leaf",
        "§core/leaf",
        "./alt/util",
        "./mid/branch_0/node",
        "./mid/branch_1/node",
        "extlib:badge",
        "norma:console",
    ] {
        if let Some(entry) = original_main.get(spelling) {
            trimmed.insert(spelling, entry.clone());
        }
    }
    missing_carriage_pkg
        .nodes
        .get_mut(&main_id)
        .unwrap()
        .analysis
        .provider_units = trimmed;
    let missing_sel = select_local_provider_edges(&missing_carriage_pkg).unwrap();
    assert_eq!(missing_sel.target_for("src/main.fab", "./core/util"), None);
    assert_eq!(
        missing_sel.retained_reason("src/main.fab", "./core/util"),
        Some(&RetainedProviderReason::MissingCarriage)
    );

    // 3. Unproved edge (present in HIR + carriage, absent from local_edges).
    let mut unproved_pkg = analyze_diamond_package(&fixture);
    unproved_pkg.imports = clone_graph_without(&unproved_pkg, &main_id, "core_util");
    let unproved_sel = select_local_provider_edges(&unproved_pkg).unwrap();
    assert_eq!(unproved_sel.target_for("src/main.fab", "./core/util"), None);
    assert_eq!(
        unproved_sel.retained_reason("src/main.fab", "./core/util"),
        Some(&RetainedProviderReason::Unproved)
    );

    // 4. Ambiguous binding (one binding points to two distinct targets).
    let mut ambig_pkg = analyze_diamond_package(&fixture);
    ambig_pkg
        .imports
        .insert_local(main_id.clone(), "core_util".to_owned(), alt_util_id.clone());
    let ambig_sel = select_local_provider_edges(&ambig_pkg).unwrap();
    assert_eq!(ambig_sel.target_for("src/main.fab", "./core/util"), None);
    assert_eq!(
        ambig_sel.retained_reason("src/main.fab", "./core/util"),
        Some(&RetainedProviderReason::Ambiguous)
    );

    // 5. Missing local document (local_edges target absent from package.nodes).
    let mut missing_doc_pkg = analyze_diamond_package(&fixture);
    missing_doc_pkg.imports = clone_graph_without(&missing_doc_pkg, &main_id, "core_util");
    let ghost_id = radix::program::analyze::ModuleId::for_spec(
        &missing_doc_pkg.spec,
        vec!["ghost_util".to_owned()],
    );
    missing_doc_pkg
        .imports
        .insert_local(main_id.clone(), "core_util".to_owned(), ghost_id);
    let missing_doc_sel = select_local_provider_edges(&missing_doc_pkg).unwrap();
    assert_eq!(
        missing_doc_sel.target_for("src/main.fab", "./core/util"),
        None
    );
    assert_eq!(
        missing_doc_sel.retained_reason("src/main.fab", "./core/util"),
        Some(&RetainedProviderReason::MissingLocalDocument)
    );

    // 6. Duplicate package-relative source path across distinct ModuleIds.
    let mut dup_source_pkg = analyze_diamond_package(&fixture);
    let dup_id = radix::program::analyze::ModuleId::for_spec(
        &dup_source_pkg.spec,
        vec!["dup_util".to_owned()],
    );
    let dup_node = dup_source_pkg.nodes[&core_util_id].clone();
    dup_source_pkg.nodes.insert(dup_id, dup_node);
    let dup_sel = select_local_provider_edges(&dup_source_pkg).unwrap();
    assert_eq!(dup_sel.target_for("src/main.fab", "./core/util"), None);
    assert_eq!(
        dup_sel.retained_reason("src/main.fab", "./core/util"),
        Some(&RetainedProviderReason::Ambiguous)
    );
    // Edges imported by a module whose own source identity collides are also retained.
    assert_eq!(dup_sel.target_for("src/core/util.fab", "./leaf"), None);
    assert_eq!(
        dup_sel.retained_reason("src/core/util.fab", "./leaf"),
        Some(&RetainedProviderReason::Ambiguous)
    );

    // 7. Extra carried entry without a corresponding HIR import stays intact.
    let mut extra_pkg = analyze_diamond_package(&fixture);
    let carried_leaf = extra_pkg.nodes[&main_id]
        .analysis
        .provider_units
        .get("./core/leaf")
        .unwrap()
        .clone();
    extra_pkg
        .nodes
        .get_mut(&main_id)
        .unwrap()
        .analysis
        .provider_units
        .insert("./implicit_extra", carried_leaf);
    let extra_sel = select_local_provider_edges(&extra_pkg).unwrap();
    assert_eq!(
        extra_sel.target_for("src/main.fab", "./implicit_extra"),
        None
    );
    assert!(
        !extra_sel
            .omittable_spellings("src/main.fab")
            .unwrap()
            .contains_key("./implicit_extra")
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn select_local_provider_edges_scales_with_graph_and_ignores_body_size() {
    use crate::emitter_package::select_local_provider_edges;

    let cases = [
        DiamondFixtureParams {
            fan_out: 2,
            cross_links: 0,
            body_lines: 0,
        },
        DiamondFixtureParams {
            fan_out: 4,
            cross_links: 0,
            body_lines: 0,
        },
        DiamondFixtureParams {
            fan_out: 8,
            cross_links: 0,
            body_lines: 0,
        },
        DiamondFixtureParams {
            fan_out: 8,
            cross_links: 2,
            body_lines: 0,
        },
        DiamondFixtureParams {
            fan_out: 8,
            cross_links: 0,
            body_lines: 40,
        },
    ];

    let mut stats_by_case = Vec::new();
    for params in cases {
        let fixture = generate_shared_import_diamond(params);
        let package = analyze_diamond_package(&fixture);
        // Hold a shared provider lock across selection to prove selection never
        // locks or recursively copies carried provider bodies.
        let held_guard = package
            .entry_node()
            .and_then(|node| node.analysis.provider_units.get("./core/leaf"))
            .and_then(radix::module::driver::CarriedProviderUnit::lock_unit)
            .unwrap();
        let start = std::time::Instant::now();
        let selection = select_local_provider_edges(&package).unwrap();
        let elapsed = start.elapsed();
        drop(held_guard);

        let stats = selection.stats();
        let expected_nodes = 4 + params.fan_out * 2;
        let expected_cross_edges: usize = (0..params.fan_out)
            .map(|branch| branch.min(params.cross_links))
            .sum();
        let expected_local_edges = 6 + 7 * params.fan_out + expected_cross_edges;
        let expected_eligible_pairs = expected_local_edges - 1 - params.fan_out;
        let expected_eligible_spellings = expected_local_edges - params.fan_out;

        assert_eq!(stats.nodes_visited, expected_nodes);
        assert_eq!(stats.local_edges_indexed, expected_local_edges);
        assert_eq!(stats.eligible_pair_count, expected_eligible_pairs);
        assert_eq!(stats.eligible_spelling_count, expected_eligible_spellings);
        assert!(stats.carriage_lookups <= stats.hir_imports_visited);
        println!(
            "SELECTION_SCALE fan_out={} cross_links={} body_lines={} nodes={} local_edges={} hir_imports={} carriage_lookups={} eligible_pairs={} eligible_spellings={} retained={} elapsed_us={}",
            params.fan_out,
            params.cross_links,
            params.body_lines,
            stats.nodes_visited,
            stats.local_edges_indexed,
            stats.hir_imports_visited,
            stats.carriage_lookups,
            stats.eligible_pair_count,
            stats.eligible_spelling_count,
            stats.retained_count,
            elapsed.as_micros(),
        );
        stats_by_case.push(stats);
    }

    // Adding cross-links increases counters by exactly the added edges.
    let no_cross = stats_by_case[2];
    let with_cross = stats_by_case[3];
    let added_cross = 13usize; // 0 + 1 + 2*6 for fan_out=8, cross_links=2
    assert_eq!(with_cross.nodes_visited, no_cross.nodes_visited);
    assert_eq!(
        with_cross.local_edges_indexed - no_cross.local_edges_indexed,
        added_cross
    );
    assert_eq!(
        with_cross.eligible_pair_count - no_cross.eligible_pair_count,
        added_cross
    );
    assert_eq!(
        with_cross.eligible_spelling_count - no_cross.eligible_spelling_count,
        added_cross
    );
    assert_eq!(
        with_cross.carriage_lookups - no_cross.carriage_lookups,
        added_cross
    );

    // Growing provider body size changes zero selection work counts.
    let body_0 = stats_by_case[2];
    let body_40 = stats_by_case[4];
    assert_eq!(body_40, body_0);
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn measure_prepared_transport(
    transport: &tempfile::TempDir,
    params: DiamondFixtureParams,
) -> (
    radix_hir_fhir::emitter_package::EmitterPackage,
    std::collections::BTreeMap<String, String>,
    DiamondTransportStats,
) {
    measure_transport_dir(transport.path(), params)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn measure_transport_dir(
    transport_dir: &Path,
    params: DiamondFixtureParams,
) -> (
    radix_hir_fhir::emitter_package::EmitterPackage,
    std::collections::BTreeMap<String, String>,
    DiamondTransportStats,
) {
    let package_json_bytes_vec = std::fs::read(transport_dir.join("package.json")).unwrap();
    let package_json_bytes = package_json_bytes_vec.len();
    let envelope: radix_hir_fhir::emitter_package::EmitterPackage =
        serde_json::from_slice(&package_json_bytes_vec).unwrap();
    envelope.validate().unwrap();
    let mut documents = std::collections::BTreeMap::new();
    let mut total_document_bytes = 0usize;
    let mut largest_document_name = String::new();
    let mut largest_document_bytes = 0usize;
    let mut direct_embedded_providers = 0usize;
    let mut total_embedded_providers = 0usize;
    let mut failed_embedded_providers = 0usize;
    let mut local_edge_count = 0usize;

    for module in &envelope.modules {
        local_edge_count += module.imports.len();
        let text = std::fs::read_to_string(transport_dir.join(&module.document)).unwrap();
        let bytes = text.len();
        total_document_bytes += bytes;
        if bytes > largest_document_bytes {
            largest_document_bytes = bytes;
            largest_document_name = format!("{} ({})", module.document, module.source);
        }
        let split = radix::module::driver::split_frontmatter(&text).unwrap();
        let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
        direct_embedded_providers += artifact.provider_units.len();
        let (nested_total, nested_failed) = count_embedded_providers(&artifact.provider_units);
        total_embedded_providers += nested_total;
        failed_embedded_providers += nested_failed;
        documents.insert(module.document.clone(), text);
    }

    let loaded = radix_hir_fhir::emitter_package::load_units(&envelope, |name| {
        documents
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing {name}"))
    })
    .unwrap();
    assert_eq!(loaded.len(), envelope.modules.len());

    let stats = DiamondTransportStats {
        fan_out: params.fan_out,
        cross_links: params.cross_links,
        body_lines: params.body_lines,
        source_lines: 0,
        local_module_count: envelope.modules.len(),
        local_edge_count,
        document_count: envelope.modules.len(),
        total_document_bytes,
        package_json_bytes,
        largest_document_name,
        largest_document_bytes,
        direct_embedded_providers,
        total_embedded_providers,
        failed_embedded_providers,
    };
    (envelope, documents, stats)
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn package_only_reduced_hir_avoids_diamond_snapshots_and_preserves_libraries() {
    use crate::emitter_package::{
        PackageProviderCarriage, prepare, prepare_with_carriage, select_local_provider_edges,
    };

    for fan_out in [2usize, 4usize, 12usize] {
        let params = DiamondFixtureParams {
            fan_out,
            cross_links: 0,
            body_lines: 0,
        };
        let fixture = generate_shared_import_diamond(params);
        let input = fixture.consumer_dir.to_str().unwrap();

        let full_default = prepare(
            input,
            Some(&fixture.vendor_home),
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "hirpackage",
            true,
        )
        .unwrap();
        let full_explicit = prepare_with_carriage(
            input,
            Some(&fixture.vendor_home),
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "hirpackage",
            true,
            PackageProviderCarriage::Full,
        )
        .unwrap();
        let reduced = prepare_with_carriage(
            input,
            Some(&fixture.vendor_home),
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "hirpackage",
            true,
            PackageProviderCarriage::OmitLocalDocuments,
        )
        .unwrap();

        // Default prepare() path stays byte-for-byte identical to explicit Full carriage.
        let full_default_json =
            std::fs::read_to_string(full_default.path().join("package.json")).unwrap();
        let full_explicit_json =
            std::fs::read_to_string(full_explicit.path().join("package.json")).unwrap();
        assert_eq!(full_default_json, full_explicit_json);

        let (_full_env, full_docs, full_stats) = measure_prepared_transport(&full_default, params);
        let (_full_exp_env, full_exp_docs, _full_exp_stats) =
            measure_prepared_transport(&full_explicit, params);
        assert_eq!(full_docs, full_exp_docs);

        let (reduced_env, reduced_docs, reduced_stats) =
            measure_prepared_transport(&reduced, params);
        let analyzed = analyze_diamond_package(&fixture);
        let selection = select_local_provider_edges(&analyzed).unwrap();

        for module in &reduced_env.modules {
            let text = &reduced_docs[&module.document];
            let split = radix::module::driver::split_frontmatter(text).unwrap();
            let artifact =
                radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
            if let Some(omittable) = selection.omittable_spellings(&module.source) {
                for spelling in omittable.keys() {
                    assert!(
                        !artifact.provider_units.contains_key(spelling),
                        "{} must omit proved local provider {spelling}",
                        module.source
                    );
                }
            }
            if module.source == "src/main.fab" {
                assert!(artifact.provider_units.contains_key("extlib:badge"));
                assert!(artifact.provider_units.contains_key("norma:console"));
            } else if module.source == "src/alt/util.fab"
                || (module.source.starts_with("src/mid/branch_")
                    && module.source.ends_with("/node.fab"))
            {
                assert!(artifact.provider_units.contains_key("extlib:badge"));
            }
        }

        // Exact library-only direct carriage count: main(2: extlib:badge + norma:console)
        // + alt/util(1: extlib:badge) + fan_out nodes(1 each: extlib:badge).
        assert_eq!(reduced_stats.direct_embedded_providers, 3 + fan_out);
        assert!(reduced_stats.total_document_bytes < full_stats.total_document_bytes);
        assert!(reduced_stats.largest_document_bytes < full_stats.largest_document_bytes);
        assert!(reduced_stats.total_embedded_providers < full_stats.total_embedded_providers);

        println!(
            "DIAMOND_REDUCED_COMPARE fan_out={fan_out} docs={} full_bytes={} reduced_bytes={} full_largest={} reduced_largest={} full_direct_providers={} reduced_direct_providers={} full_total_providers={} reduced_total_providers={}",
            reduced_stats.document_count,
            full_stats.total_document_bytes,
            reduced_stats.total_document_bytes,
            full_stats.largest_document_bytes,
            reduced_stats.largest_document_bytes,
            full_stats.direct_embedded_providers,
            reduced_stats.direct_embedded_providers,
            full_stats.total_embedded_providers,
            reduced_stats.total_embedded_providers,
        );
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn package_only_reduced_hir_never_locks_omitted_local_providers_before_encoding() {
    use crate::emitter_package::{encode_package_module_hir, select_local_provider_edges};

    let params = DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    };
    let fixture = generate_shared_import_diamond(params);
    let package = analyze_diamond_package(&fixture);
    let selection = select_local_provider_edges(&package).unwrap();
    let main_node = package.entry_node().unwrap();
    let input = faber_cli::package::absolutize_path(&fixture.consumer_dir);
    let config = faber_cli::package::apply_manifest_check_budgets(
        faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir),
        &input,
        None,
        None,
    )
    .with_library_home(faber_cli::package::absolutize_path(&fixture.vendor_home));

    let full_baseline =
        encode_package_module_hir("src/main.fab", &main_node.analysis, &config, false, None)
            .unwrap();
    let direct_full = radix::services::encode_portable_hir_package_document(
        "src/main.fab",
        &main_node.analysis,
        &config,
        false,
    )
    .unwrap();
    assert_eq!(full_baseline, direct_full);

    // Hold locks on every unique proved omitted local provider of `src/main.fab`.
    let mut locked_ptrs = std::collections::BTreeSet::new();
    let mut guards = Vec::new();
    for spelling in selection
        .omittable_spellings("src/main.fab")
        .unwrap()
        .keys()
    {
        if let Some(radix::module::driver::CarriedProviderUnit::Unit(shared)) =
            main_node.analysis.provider_units.get(spelling)
            && locked_ptrs.insert(std::sync::Arc::as_ptr(shared) as usize)
        {
            guards.push(shared.lock().unwrap());
        }
    }
    assert!(!guards.is_empty());

    let reduced_neutral = encode_package_module_hir(
        "src/main.fab",
        &main_node.analysis,
        &config,
        false,
        Some(&selection),
    )
    .unwrap();
    let reduced_widened = encode_package_module_hir(
        "src/main.fab",
        &main_node.analysis,
        &config,
        true,
        Some(&selection),
    )
    .unwrap();
    drop(guards);

    for doc in [&reduced_neutral, &reduced_widened] {
        let split = radix::module::driver::split_frontmatter(doc).unwrap();
        let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
        assert_eq!(
            artifact
                .provider_units
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["extlib:badge", "norma:console"]
        );
    }

    let full_after =
        encode_package_module_hir("src/main.fab", &main_node.analysis, &config, false, None)
            .unwrap();
    assert_eq!(full_baseline, full_after);
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn analyze_portable_fixture(
    dir: &Path,
    name: &str,
    source: &str,
) -> radix::module::driver::AnalyzedModule {
    let config = radix::Config::default().with_target(radix::Target::HirFhir);
    let session = radix::Session::new(config);
    let path = dir.join(name);
    let path_str = path.to_str().unwrap();
    radix::program::analyze_prepared_program_name(&session, path_str, source).unwrap()
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn snapshot_omits_top_level_local_without_locking_and_preserves_nested_collision() {
    use radix::module::driver::CarriedProviderUnit;
    use radix_hir_fhir::ProviderCarriageEntryWire;
    use std::collections::BTreeSet;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("inner.fab"),
        "@ public\nfn value(signed x) → signed { return x + 1 }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("helper.fab"),
        "import from \"./inner\" inner\n@ public\nfn local_fn(signed x) → signed { return inner.value(x) }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("ext_helper.fab"),
        "@ public\nfn ext_fn(signed x) → signed { return x + 10 }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("ext.fab"),
        "import from \"./ext_helper\" ext_helper\n@ public\nfn run(signed x) → signed { return ext_helper.ext_fn(x) }\n",
    )
    .unwrap();
    let main_src = concat!(
        "import from \"./helper\" helper\n",
        "import from \"./ext\" ext\n",
        "main { print helper.local_fn(1)\n print ext.run(2) }\n",
    );
    std::fs::write(dir.path().join("main.fab"), main_src).unwrap();

    let unit = analyze_portable_fixture(dir.path(), "main.fab", main_src);

    // Clone the nested handle from `./ext` and re-insert it under the colliding
    // raw spelling `./helper` inside `./ext`'s nested view.
    let ext_shared = match unit.provider_units.get("./ext").unwrap() {
        CarriedProviderUnit::Unit(shared) => shared.clone(),
        CarriedProviderUnit::Failed { message } => panic!("unexpected failure: {message}"),
    };
    {
        let mut ext_guard = ext_shared.lock().unwrap();
        let colliding = ext_guard.nested.get("./ext_helper").unwrap().clone();
        ext_guard.nested.insert("./helper", colliding);
    }

    // Hold locks on both top-level `./helper` and its nested `./inner` across
    // pre-encoding snapshot construction to prove omitted top-level entries are
    // never locked or recursed into.
    let local_guard = unit
        .provider_units
        .get("./helper")
        .unwrap()
        .lock_unit()
        .unwrap();
    let inner_guard = local_guard
        .nested
        .get("./inner")
        .unwrap()
        .lock_unit()
        .unwrap();

    let omitted = BTreeSet::from(["./helper".to_owned()]);
    let artifact = radix::hir::serialize::from_analyzed_with_omitted_providers(
        &unit, "", "main.fab", &omitted,
    );

    drop(inner_guard);
    drop(local_guard);

    assert!(
        !artifact.provider_units.contains_key("./helper"),
        "omitted top-level local provider must not be snapshotted"
    );
    let Some(ProviderCarriageEntryWire::Unit(ext_wire)) = artifact.provider_units.get("./ext")
    else {
        panic!("retained provider `./ext` missing from pre-encoding snapshot");
    };
    assert!(
        ext_wire.nested.contains_key("./ext_helper"),
        "retained provider must keep its own nested dependencies"
    );
    assert!(
        ext_wire.nested.contains_key("./helper"),
        "omission filter must never recurse into retained nested provider spellings"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn omission_never_drops_failed_provider_markers() {
    use radix::module::driver::CarriedProviderUnit;
    use radix_hir_fhir::ProviderCarriageEntryWire;
    use std::collections::BTreeSet;

    let dir = tempfile::tempdir().unwrap();
    let source = "main { print 1 }\n";
    std::fs::write(dir.path().join("main.fab"), source).unwrap();
    let mut unit = analyze_portable_fixture(dir.path(), "main.fab", source);
    unit.provider_units.insert(
        "./helper",
        CarriedProviderUnit::Failed {
            message: "simulated analysis failure".to_owned(),
        },
    );

    let omitted = BTreeSet::from(["./helper".to_owned()]);
    let artifact = radix::hir::serialize::from_analyzed_with_omitted_providers(
        &unit, "", "main.fab", &omitted,
    );
    match artifact.provider_units.get("./helper") {
        Some(ProviderCarriageEntryWire::Failed { message }) => {
            assert_eq!(message, "simulated analysis failure");
        }
        other => panic!("expected retained Failed marker, got {other:?}"),
    }

    let errors = radix::services::encode_portable_hir_package_document_with_omitted_providers(
        "main.fab",
        &unit,
        &radix::Config::default(),
        false,
        &omitted,
    )
    .expect_err("package encoder must still reject retained Failed provider markers");
    assert!(
        errors.iter().any(radix::diagnostics::Diagnostic::is_error),
        "expected error diagnostic for retained Failed marker"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn reduced_package_encoding_exercises_both_float_widen_settings_without_mutating_shared_analysis() {
    use radix_hir_fhir::ProviderCarriageEntryWire;
    use std::collections::BTreeSet;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("local.fab"),
        "@ public\nfn local_calc(f32 a, f32 b) → f32 { return (a + b) - a }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("ext_leaf.fab"),
        "@ public\nfn leaf_calc(f32 a, f32 b) → f32 { return (a + b) - a }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("ext.fab"),
        "import from \"./ext_leaf\" ext_leaf\n@ public\nfn ext_calc(f32 a, f32 b) → f32 { return ext_leaf.leaf_calc(a, b) }\n",
    )
    .unwrap();
    let main_src = concat!(
        "import from \"./local\" local\n",
        "import from \"./ext\" ext\n",
        "fn root_calc(f32 a, f32 b) → f32 { return (a + b) - a }\n",
        "main { print root_calc(1.0, 2.0)\n print local.local_calc(1.0, 2.0)\n print ext.ext_calc(1.0, 2.0) }\n",
    );
    std::fs::write(dir.path().join("main.fab"), main_src).unwrap();

    let unit = analyze_portable_fixture(dir.path(), "main.fab", main_src);
    let config = radix::Config::default().with_target(radix::Target::HirFhir);
    let full_before =
        radix::services::encode_portable_hir_package_document("main.fab", &unit, &config, false)
            .unwrap();

    let local_guard = unit
        .provider_units
        .get("./local")
        .unwrap()
        .lock_unit()
        .unwrap();
    let omitted = BTreeSet::from(["./local".to_owned()]);
    let reduced_neutral =
        radix::services::encode_portable_hir_package_document_with_omitted_providers(
            "main.fab", &unit, &config, false, &omitted,
        )
        .unwrap();
    let reduced_widened =
        radix::services::encode_portable_hir_package_document_with_omitted_providers(
            "main.fab", &unit, &config, true, &omitted,
        )
        .unwrap();
    drop(local_guard);

    let decode_doc = |doc: &str| {
        let split = radix::module::driver::split_frontmatter(doc).unwrap();
        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap()
    };
    let neutral_artifact = decode_doc(&reduced_neutral);
    let widened_artifact = decode_doc(&reduced_widened);

    assert!(!neutral_artifact.provider_units.contains_key("./local"));
    assert!(!widened_artifact.provider_units.contains_key("./local"));
    assert!(!format!("{:?}", neutral_artifact.hir).contains("Conversion"));
    assert!(format!("{:?}", widened_artifact.hir).contains("Conversion"));

    let ProviderCarriageEntryWire::Unit(neutral_ext) =
        neutral_artifact.provider_units.get("./ext").unwrap()
    else {
        panic!("neutral retained ./ext missing");
    };
    let ProviderCarriageEntryWire::Unit(neutral_leaf) =
        neutral_ext.nested.get("./ext_leaf").unwrap()
    else {
        panic!("neutral retained ./ext_leaf missing");
    };
    assert!(!format!("{:?}", neutral_leaf.hir).contains("Conversion"));

    let ProviderCarriageEntryWire::Unit(widened_ext) =
        widened_artifact.provider_units.get("./ext").unwrap()
    else {
        panic!("widened retained ./ext missing");
    };
    let ProviderCarriageEntryWire::Unit(widened_leaf) =
        widened_ext.nested.get("./ext_leaf").unwrap()
    else {
        panic!("widened retained ./ext_leaf missing");
    };
    assert!(format!("{:?}", widened_leaf.hir).contains("Conversion"));

    // Shared analysis and full encoding remain byte-for-byte untouched.
    let full_after =
        radix::services::encode_portable_hir_package_document("main.fab", &unit, &config, false)
            .unwrap();
    assert_eq!(full_before, full_after);
    assert!(!format!("{:?}", unit.hir).contains("Conversion"));
    let shared_local = unit
        .provider_units
        .get("./local")
        .unwrap()
        .lock_unit()
        .unwrap();
    assert!(!format!("{:?}", shared_local.hir).contains("Conversion"));
    drop(shared_local);
    let shared_ext = unit
        .provider_units
        .get("./ext")
        .unwrap()
        .lock_unit()
        .unwrap();
    let shared_leaf = shared_ext
        .nested
        .get("./ext_leaf")
        .unwrap()
        .lock_unit()
        .unwrap();
    assert!(!format!("{:?}", shared_leaf.hir).contains("Conversion"));
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn empty_omission_set_and_default_standalone_and_cache_paths_stay_identical() {
    use std::collections::BTreeSet;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("dep.fab"),
        "@ public\nfn value() → signed { return 7 }\n",
    )
    .unwrap();
    let source = "import from \"./dep\" dep\nmain { print dep.value() }\n";
    let main_path = dir.path().join("main.fab");
    std::fs::write(&main_path, source).unwrap();

    let config = radix::Config::default().with_target(radix::Target::HirFhir);
    let unit = analyze_portable_fixture(dir.path(), "main.fab", source);

    let mut full_artifact = radix::hir::serialize::from_analyzed(&unit, "", "main.fab");
    let mut empty_omitted_artifact = radix::hir::serialize::from_analyzed_with_omitted_providers(
        &unit,
        "",
        "main.fab",
        &BTreeSet::new(),
    );
    full_artifact.analysis_stamp = 0;
    empty_omitted_artifact.analysis_stamp = 0;
    assert_eq!(
        radix_hir_fhir::encode_sexp(&full_artifact).unwrap(),
        radix_hir_fhir::encode_sexp(&empty_omitted_artifact).unwrap()
    );

    let standalone_a =
        radix::services::emit_portable_hir_document(&config, main_path.to_str().unwrap(), source)
            .unwrap();
    let standalone_b =
        radix::services::emit_portable_hir_document(&config, main_path.to_str().unwrap(), source)
            .unwrap();
    assert_eq!(standalone_a.text, standalone_b.text);
    let standalone_split = radix::module::driver::split_frontmatter(&standalone_a.text).unwrap();
    let standalone_artifact =
        radix_hir_fhir::decode_sexp(standalone_split.hir_section().unwrap().content).unwrap();
    assert!(standalone_artifact.provider_units.contains_key("./dep"));

    let dual = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{source}");
    let cached_a = radix::services::refresh_portable_hir_cache(&config, &main_path, &dual).unwrap();
    let cached_b = radix::services::refresh_portable_hir_cache(&config, &main_path, &dual).unwrap();
    assert_eq!(cached_a.text, cached_b.text);
    radix::services::verify_portable_hir_cache(&config, &main_path, &cached_a.text).unwrap();

    let debug_payload =
        radix::services::debug_portable_hir_payload(&config, main_path.to_str().unwrap(), &dual)
            .unwrap();
    let cache_split = radix::module::driver::split_frontmatter(&cached_a.text).unwrap();
    let cache_section = cache_split.hir_section().unwrap();
    assert_eq!(debug_payload.text, cache_section.content);
    let cache_stamp = cache_section.digest.unwrap();
    let mut expected_cache_artifact =
        radix::hir::serialize::from_analyzed(&unit, cache_stamp, "main.fab");
    expected_cache_artifact.analysis_stamp = 0;
    expected_cache_artifact.provider_units.clear();
    let mut expected_cache_text = radix_hir_fhir::encode_sexp(&expected_cache_artifact).unwrap();
    if !expected_cache_text.ends_with('\n') {
        expected_cache_text.push('\n');
    }
    assert_eq!(cache_section.content, expected_cache_text);
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn dispatch_selects_reduced_package_carriage_strictly_by_capability() {
    let mut reduced_totals = Vec::new();
    let mut full_totals = Vec::new();

    for fan_out in [2usize, 4usize] {
        let params = DiamondFixtureParams {
            fan_out,
            cross_links: 0,
            body_lines: 0,
        };
        let fixture = generate_shared_import_diamond(params);
        let input = fixture.consumer_dir.to_str().unwrap();

        let cases = [
            ("wasm", "", false),
            ("wasm", r#", "package_omit_local_providers":false"#, false),
            ("wasm", r#", "package_omit_local_providers":true"#, true),
            ("otherpkg", "", false),
            ("otherpkg", r#", "package_omit_local_providers":true"#, true),
        ];

        for (target, extra_caps, expect_reduced) in cases {
            let dir = tempfile::tempdir().unwrap();
            let caps = caps_json(
                target,
                &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
                &format!(r#", "supports_package":true{extra_caps}"#),
            );
            std::fs::write(dir.path().join("caps.json"), caps).unwrap();
            let capture = dir.path().join("capture");
            let script = format!(
                "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cp -R \"$2\" '{}' ; echo ok; fi\n",
                capture.display()
            );
            write_executable(dir.path(), &format!("faber-emit-{target}"), &script);
            let output = dir.path().join("artifact");

            with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
                emit_with_mode(
                    target,
                    input,
                    None,
                    Some(&output),
                    None,
                    true,
                    Some(&fixture.vendor_home),
                    Tier::preparation_available,
                    &canned_prepare,
                )
                .unwrap();
            });

            let (env, docs, stats) = measure_transport_dir(&capture, params);
            assert_eq!(
                stats.failed_embedded_providers, 0,
                "case target={target} extra={extra_caps}"
            );
            let main_mod = env
                .modules
                .iter()
                .find(|m| m.source == "src/main.fab")
                .unwrap();
            let main_split =
                radix::module::driver::split_frontmatter(&docs[&main_mod.document]).unwrap();
            let main_art =
                radix_hir_fhir::decode_sexp(main_split.hir_section().unwrap().content).unwrap();
            assert!(
                main_art.provider_units.contains_key("extlib:badge"),
                "extlib:badge must remain embedded for target={target} extra={extra_caps}"
            );

            let analyzed = analyze_diamond_package(&fixture);
            let selection = crate::emitter_package::select_local_provider_edges(&analyzed).unwrap();
            if expect_reduced {
                for module in &env.modules {
                    let split =
                        radix::module::driver::split_frontmatter(&docs[&module.document]).unwrap();
                    let artifact =
                        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
                    if let Some(omittable) = selection.omittable_spellings(&module.source) {
                        for spelling in omittable.keys() {
                            assert!(
                                !artifact.provider_units.contains_key(spelling),
                                "{} must omit proved local provider {spelling} (fan_out={fan_out}, target={target})",
                                module.source
                            );
                        }
                    }
                    if module.source == "src/main.fab" {
                        assert!(artifact.provider_units.contains_key("norma:console"));
                    }
                }
                // Library-only direct carriage count: main(2: extlib:badge + norma:console)
                // + alt/util(1: extlib:badge) + fan_out nodes(1 each: extlib:badge).
                assert_eq!(
                    stats.direct_embedded_providers,
                    3 + fan_out,
                    "only library-only providers should remain directly embedded (fan_out={fan_out}, target={target})"
                );
                if target == "wasm" {
                    reduced_totals.push(stats.total_document_bytes);
                }
            } else {
                assert!(
                    stats.direct_embedded_providers > 3 + fan_out,
                    "unadvertised consumer must receive full duplicated local providers (fan_out={fan_out}, target={target})"
                );
                if target == "wasm" && extra_caps.is_empty() {
                    full_totals.push(stats.total_document_bytes);
                }
            }
        }
    }

    assert!(
        reduced_totals[0] < full_totals[0] && reduced_totals[1] < full_totals[1],
        "reduced carriage must shrink package HIR bytes: full={full_totals:?} reduced={reduced_totals:?}"
    );
    let full_growth = full_totals[1] - full_totals[0];
    let reduced_growth = reduced_totals[1] - reduced_totals[0];
    assert!(
        reduced_growth < full_growth,
        "reduced carriage must eliminate duplicated local growth (full_growth={full_growth}, reduced_growth={reduced_growth})"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn reduced_capability_preserves_schema_mismatch_refusal_rational_and_standalone_checks() {
    // 1. Schema mismatch fails closed before invoking emit.
    let dir = tempfile::tempdir().unwrap();
    let bad_caps = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_omit_local_providers":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    std::fs::write(dir.path().join("caps.json"), bad_caps).unwrap();
    let invoked = dir.path().join("invoked");
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else touch '{}'; fi\n",
            invoked.display()
        ),
    );
    let fixture = generate_shared_import_diamond(DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    });
    let schema_err = with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            "wasm",
            fixture.consumer_dir.to_str().unwrap(),
            None,
            None,
            None,
            true,
            Some(&fixture.vendor_home),
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert!(!invoked.exists(), "schema mismatch must prevent emit spawn");
    assert!(schema_err.contains("schema version"), "{schema_err}");

    // 2. Structured refusal fails closed without publishing output.
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "wasm",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true, "package_omit_local_providers":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    let refused_out = dir.path().join("out.wasm");
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        concat!(
            "#!/bin/sh\n",
            "if [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; ",
            "else printf '%s\\n' '{\"kind\":\"refusal\",\"category\":\"unsupported\",\"issue\":\"wasm_test_refusal\",\"target\":\"wasm\",\"shape\":\"test\",\"message\":\"refused for test\"}' >&2; exit 2; fi\n",
        ),
    );
    let refusal_err = with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            "wasm",
            fixture.consumer_dir.to_str().unwrap(),
            None,
            Some(&refused_out),
            None,
            true,
            Some(&fixture.vendor_home),
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert!(!refused_out.exists(), "refusal must never publish output");
    assert!(refusal_err.contains("plugin refusal"), "{refusal_err}");

    // 3. Rational rejection still rejects a rational inside an omitted local provider module.
    let rat_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        rat_dir.path().join("faber.toml"),
        "[package]\nname = \"ratpkg\"\nversion = \"0.1.0\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        rat_dir.path().join("local.fab"),
        "+++\nlocale = \"en\"\n+++\n\nfn private_tenth() → rational {\n    return 0.1\n}\n\n@ public\nfn value() → signed {\n    return 1\n}\n",
    )
    .unwrap();
    std::fs::write(
        rat_dir.path().join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./local\" local\nmain {\n    print local.value()\n}\n",
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "wasm",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true, "package_omit_local_providers":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    let rat_invoked = dir.path().join("rat_invoked");
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else touch '{}'; fi\n",
            rat_invoked.display()
        ),
    );
    let rat_err = with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            "wasm",
            rat_dir.path().to_str().unwrap(),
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
    assert!(
        !rat_invoked.exists(),
        "rational package must be rejected before spawning plugin"
    );
    assert!(rat_err.contains("rational"), "{rat_err}");

    // 4. Standalone single-file emit retains embedded local provider even when capability is advertised.
    let single_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        single_dir.path().join("dep.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn value() → signed { return 7 }\n",
    )
    .unwrap();
    let single_main = single_dir.path().join("main.fab");
    let single_source =
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./dep\" dep\nmain { print dep.value() }\n";
    std::fs::write(&single_main, single_source).unwrap();
    let standalone_doc = radix::services::emit_portable_hir_document(
        &radix::Config::default().with_target(radix::Target::HirFhir),
        single_main.to_str().unwrap(),
        single_source,
    )
    .unwrap()
    .text;
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "wasm",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true, "package_omit_local_providers":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    let received = dir.path().join("received.fab");
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cat > \"$MOCK_RECEIVED\"; echo ok; fi\n",
    );
    let standalone_prepare = |tier: Tier, _: &TierInput<'_>| {
        assert_eq!(tier, Tier::Hir);
        Ok(standalone_doc.clone())
    };
    with_mock_env(dir.path(), &received, None, |_| {
        emit_with_mode(
            "wasm",
            single_main.to_str().unwrap(),
            None,
            None,
            None,
            false,
            None,
            Tier::preparation_available,
            &standalone_prepare,
        )
        .unwrap();
    });
    let received_text = std::fs::read_to_string(&received).unwrap();
    let split = radix::module::driver::split_frontmatter(&received_text).unwrap();
    let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    assert!(
        artifact.provider_units.contains_key("./dep"),
        "standalone emit must retain embedded local provider even when plugin advertises package_omit_local_providers"
    );
}

#[path = "emitter_package_compact_test.rs"]
mod compact_tests;

#[path = "emitter_package_streaming_test.rs"]
mod streaming_tests;

#[path = "emitter_package_preflight_reuse_test.rs"]
mod preflight_reuse_tests;

#[path = "emitter_package_bfab_test.rs"]
mod bfab_tests;

#[path = "emitter_package_test_plan_test.rs"]
mod test_plan_tests;
