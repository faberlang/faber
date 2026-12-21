//! Protocol v1 test-emission capability parsing, validation, and negotiation tests.

use faber_emitter_protocol::{
    Capabilities, HIR_SCHEMA, InputTransport, OutputDestination, TEST_EMISSION_VERSION_V1,
    TestEmissionCapabilities, TestEmissionRequest, TestOutputLayout, resolve_output_destination,
    safe_manifest_filename,
};

fn base_descriptor(extra_fields: &str) -> String {
    format!(
        r#"{{"protocol_version":1,"target":"rust","description":"Rust emitter","output_extension":"rs","supports_package":true,"supports_build":true,"distinct_build_verb":true,"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]{extra_fields}}}"#
    )
}

fn bundle_descriptor(extra_fields: &str) -> String {
    base_descriptor(&format!(r#","package_files_v1":true{extra_fields}"#))
}

fn default_request() -> TestEmissionRequest {
    TestEmissionRequest {
        is_package: false,
        has_multiple_units: false,
        entryless_library: false,
        test_only: false,
        requested_layout: None,
        destination: OutputDestination::Stdout,
    }
}

#[test]
fn legacy_and_explicit_disabled_plugins_fail_closed() {
    let legacy: Capabilities =
        serde_json::from_str(&base_descriptor("")).expect("legacy descriptor parses");
    assert!(legacy.test_emission.is_none());
    assert!(!legacy.supports_tests());
    legacy.validate().expect("legacy descriptor validates");

    let err = legacy
        .negotiate_test_emission(default_request())
        .expect_err("legacy plugin must refuse --with-tests");
    assert_eq!(err.status, 69);
    assert_eq!(err.refusal.kind, "target_refusal");
    assert_eq!(err.refusal.category, "unsupported");
    assert_eq!(err.refusal.target.as_str(), Some("rust"));
    assert_eq!(
        err.refusal.issue.as_str(),
        Some("rust_test_emission_unsupported")
    );
    let failure = err.into_failure();
    assert_eq!(failure.status, 69);
    assert!(failure.rendered);

    let c_disabled: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"c","description":"C emitter","output_extension":"c","supports_package":true,"supports_build":true,"distinct_build_verb":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}],"test_emission":{{"version":1,"supported":false}}}}"#
    ))
    .expect("explicit disabled C descriptor parses");
    assert!(!c_disabled.supports_tests());
    c_disabled
        .validate()
        .expect("disabled descriptor validates");
    let c_err = c_disabled
        .check_test_emission(default_request())
        .expect_err("explicitly disabled C target must fail closed");
    assert_eq!(c_err.status, 69);
    assert!(c_err.rendered);
    assert!(c_err.to_string().contains("unsupported"));

    let null_caps: Capabilities =
        serde_json::from_str(&base_descriptor(r#","test_emission":null"#))
            .expect("null test_emission parses as unsupported");
    assert!(null_caps.test_emission.is_none());
    assert!(!null_caps.supports_tests());
}

#[test]
fn parses_and_validates_supported_test_emission_descriptors() {
    let rust_caps: Capabilities = serde_json::from_str(&bundle_descriptor(
        r#","library_output_extension":"rs","test_emission":{"version":1,"supported":true,"layouts":["inline"],"supports_entryless_library":true,"supports_test_only_inputs":true,"manifest_filenames":["Cargo.toml"],"future_field":true}"#,
    ))
    .expect("rust library+test bundle descriptor parses");
    assert!(rust_caps.supports_tests());
    rust_caps
        .validate()
        .expect("package_files_v1 + library_output_extension allowed with entryless test support");

    let tests = rust_caps.test_emission.as_ref().expect("present");
    assert_eq!(tests.version, TEST_EMISSION_VERSION_V1);
    assert!(tests.supports_layout(TestOutputLayout::Inline));
    assert!(!tests.supports_layout(TestOutputLayout::Companion));
    assert!(tests.supports_entryless_library);
    assert!(tests.supports_test_only_inputs);
    assert!(tests.allows_manifest("Cargo.toml"));
    assert!(!tests.allows_manifest("Package.swift"));

    let swift_caps: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"swift","output_extension":"swift","supports_package":true,"supports_build":true,"distinct_build_verb":true,"package_files_v1":true,"library_output_extension":"swift","input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}],"test_emission":{{"version":1,"supported":true,"layouts":["inline","companion"],"supports_entryless_library":true,"supports_test_only_inputs":true,"manifest_filenames":["Package.swift"]}}}}"#
    ))
    .expect("swift dual-layout descriptor parses");
    swift_caps.validate().expect("swift descriptor validates");
}

#[test]
fn rejects_invalid_capability_invariants() {
    for bad in [
        r#","test_emission":true"#,
        r#","test_emission":{"version":2,"supported":true,"layouts":["inline"]}"#,
        r#","test_emission":{"version":0,"supported":false}"#,
        r#","test_emission":{"version":1,"supported":false,"layouts":["inline"]}"#,
        r#","test_emission":{"version":1,"supported":false,"supports_entryless_library":true}"#,
        r#","test_emission":{"version":1,"supported":false,"supports_test_only_inputs":true}"#,
        r#","test_emission":{"version":1,"supported":false,"manifest_filenames":["Cargo.toml"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":[]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["nested"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline","inline"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["../Cargo.toml"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["sub/Cargo.toml"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["faber.toml"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["FABER.TOML"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":[".faber-rust-modules.json"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["foo.fab"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["foo.proba"]}"#,
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["Cargo.toml","cargo.toml"]}"#,
    ] {
        assert!(
            serde_json::from_str::<Capabilities>(&bundle_descriptor(bad)).is_err(),
            "invalid test_emission descriptor must fail parsing: {bad}"
        );
    }

    // Companion layout without package_files_v1 fails validate().
    let no_bundle_companion: Capabilities = serde_json::from_str(&base_descriptor(
        r#","test_emission":{"version":1,"supported":true,"layouts":["companion"]}"#,
    ))
    .expect("parses before cross-field validate");
    assert!(no_bundle_companion.validate().is_err());

    // Manifest filenames without package_files_v1 fail validate().
    let no_bundle_manifest: Capabilities = serde_json::from_str(&base_descriptor(
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline"],"manifest_filenames":["Cargo.toml"]}"#,
    ))
    .expect("parses before cross-field validate");
    assert!(no_bundle_manifest.validate().is_err());

    // package_files_v1 + library_output_extension without supports_entryless_library stays rejected.
    let lib_without_flag: Capabilities = serde_json::from_str(&bundle_descriptor(
        r#","library_output_extension":"rs","test_emission":{"version":1,"supported":true,"layouts":["inline"],"supports_entryless_library":false}"#,
    ))
    .expect("parses before cross-field validate");
    assert!(lib_without_flag.validate().is_err());

    let legacy_lib_bundle: Capabilities =
        serde_json::from_str(&bundle_descriptor(r#","library_output_extension":"rs""#))
            .expect("parses before cross-field validate");
    assert!(legacy_lib_bundle.validate().is_err());

    // supports_entryless_library requires package + distinct build.
    let no_pkg_entryless: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"ex","output_extension":"ex","supports_package":false,"supports_build":true,"distinct_build_verb":false,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}],"test_emission":{{"version":1,"supported":true,"layouts":["inline"],"supports_entryless_library":true}}}}"#
    ))
    .expect("parses before cross-field validate");
    assert!(no_pkg_entryless.validate().is_err());
}

#[test]
fn safe_manifest_filename_accepts_target_manifests_and_rejects_unsafe_names() {
    for valid in [
        "Cargo.toml",
        "Package.swift",
        "go.mod",
        "package.json",
        "pyproject.toml",
        "tsconfig.test.json",
        "Makefile",
    ] {
        assert!(safe_manifest_filename(valid), "expected valid: {valid}");
    }
    for invalid in [
        "",
        ".",
        "..",
        ".env",
        ".faber-rust-modules.json",
        "Cargo.",
        "Cargo..toml",
        "../Cargo.toml",
        "dir/Cargo.toml",
        "dir\\Cargo.toml",
        "Cargo:toml",
        "Cargo toml",
        "faber.toml",
        "FABER.TOML",
        "faber-rust-modules.json",
        "suite.fab",
        "suite.proba",
        "SUITE.PROBA",
    ] {
        assert!(
            !safe_manifest_filename(invalid),
            "expected invalid: {invalid}"
        );
    }
}

#[test]
fn negotiates_input_transport_and_output_destination_separately() {
    let inline_caps: Capabilities = serde_json::from_str(&bundle_descriptor(
        r#","library_output_extension":"rs","test_emission":{"version":1,"supported":true,"layouts":["inline"],"supports_entryless_library":true,"supports_test_only_inputs":true,"manifest_filenames":["Cargo.toml"]}"#,
    ))
    .expect("inline caps");

    // Single file with no sibling section: SingleDocument + Inline + non-bundle.
    let single = inline_caps
        .negotiate_test_emission(default_request())
        .expect("single file negotiates");
    assert_eq!(single.input_transport, InputTransport::SingleDocument);
    assert_eq!(single.output_layout, TestOutputLayout::Inline);
    assert!(!single.use_bundle_verb);

    // Named file with sibling `+++ faber test` section on inline target:
    // PackageEnvelope input transport, Inline single-artifact output!
    let sibling = inline_caps
        .negotiate_test_emission(TestEmissionRequest {
            has_multiple_units: true,
            destination: OutputDestination::SingleFile,
            ..default_request()
        })
        .expect("sibling section negotiates inline single-file output over package envelope");
    assert_eq!(sibling.input_transport, InputTransport::PackageEnvelope);
    assert_eq!(sibling.output_layout, TestOutputLayout::Inline);
    assert!(!sibling.use_bundle_verb);

    // Same sibling input to stdout also stays valid for inline output.
    let sibling_stdout = inline_caps
        .negotiate_test_emission(TestEmissionRequest {
            has_multiple_units: true,
            destination: OutputDestination::Stdout,
            ..default_request()
        })
        .expect("sibling section negotiates inline stdout");
    assert_eq!(
        sibling_stdout.input_transport,
        InputTransport::PackageEnvelope
    );
    assert_eq!(sibling_stdout.output_layout, TestOutputLayout::Inline);
    assert!(!sibling_stdout.use_bundle_verb);

    // Entryless library bundle into --out-dir uses PackageEnvelope + bundle verb.
    let lib = inline_caps
        .negotiate_test_emission(TestEmissionRequest {
            is_package: true,
            entryless_library: true,
            destination: OutputDestination::BundleDir,
            ..default_request()
        })
        .expect("entryless library negotiates");
    assert_eq!(lib.input_transport, InputTransport::PackageEnvelope);
    assert_eq!(lib.output_layout, TestOutputLayout::Inline);
    assert!(lib.use_bundle_verb);

    // Companion-only plugin requires --out-dir and refuses stdout / -o.
    let companion_caps: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"python","output_extension":"py","supports_package":true,"supports_build":true,"distinct_build_verb":true,"package_files_v1":true,"library_output_extension":"py","input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}],"test_emission":{{"version":1,"supported":true,"layouts":["companion"],"supports_entryless_library":true,"supports_test_only_inputs":false}}}}"#
    ))
    .expect("companion caps");

    for bad_dest in [OutputDestination::Stdout, OutputDestination::SingleFile] {
        let err = companion_caps
            .negotiate_test_emission(TestEmissionRequest {
                destination: bad_dest,
                ..default_request()
            })
            .expect_err("companion output must reject non-directory destinations");
        assert_eq!(err.status, 64);
        assert_eq!(
            err.refusal.issue.as_str(),
            Some("test_companion_requires_out_dir")
        );
    }

    let comp = companion_caps
        .negotiate_test_emission(TestEmissionRequest {
            has_multiple_units: true,
            destination: OutputDestination::BundleDir,
            ..default_request()
        })
        .expect("companion into out-dir negotiates");
    assert_eq!(comp.input_transport, InputTransport::PackageEnvelope);
    assert_eq!(comp.output_layout, TestOutputLayout::Companion);
    assert!(comp.use_bundle_verb);

    // Test-only input refused when supports_test_only_inputs is false.
    let test_only_err = companion_caps
        .negotiate_test_emission(TestEmissionRequest {
            test_only: true,
            destination: OutputDestination::BundleDir,
            ..default_request()
        })
        .expect_err("unsupported test-only input must fail closed");
    assert_eq!(test_only_err.status, 69);
    assert_eq!(
        test_only_err.refusal.issue.as_str(),
        Some("test_only_input_unsupported")
    );

    // Dual-layout plugin defaults to Inline on stdout/-o, Companion on BundleDir,
    // and rejects explicit Companion with SingleFile.
    let dual_caps: Capabilities = serde_json::from_str(&bundle_descriptor(
        r#","test_emission":{"version":1,"supported":true,"layouts":["inline","companion"]}"#,
    ))
    .expect("dual caps");
    assert_eq!(
        dual_caps
            .negotiate_test_emission(TestEmissionRequest {
                destination: OutputDestination::SingleFile,
                ..default_request()
            })
            .expect("dual single-file")
            .output_layout,
        TestOutputLayout::Inline
    );
    assert_eq!(
        dual_caps
            .negotiate_test_emission(TestEmissionRequest {
                destination: OutputDestination::BundleDir,
                ..default_request()
            })
            .expect("dual bundle-dir")
            .output_layout,
        TestOutputLayout::Companion
    );
    assert_eq!(
        dual_caps
            .negotiate_test_emission(TestEmissionRequest {
                requested_layout: Some(TestOutputLayout::Companion),
                destination: OutputDestination::SingleFile,
                ..default_request()
            })
            .expect_err("explicit companion + -o must fail closed")
            .refusal
            .issue
            .as_str(),
        Some("test_companion_requires_out_dir")
    );

    // Unsupported explicit layout fails closed.
    let layout_err = inline_caps
        .negotiate_test_emission(TestEmissionRequest {
            requested_layout: Some(TestOutputLayout::Companion),
            destination: OutputDestination::BundleDir,
            ..default_request()
        })
        .expect_err("unsupported layout must fail closed");
    assert_eq!(layout_err.status, 69);
    assert_eq!(
        layout_err.refusal.issue.as_str(),
        Some("test_layout_companion_unsupported")
    );

    // Conflicting destinations (-o + --out-dir) fail closed.
    let conflict = resolve_output_destination(true, true)
        .expect_err("conflicting output destinations must fail closed");
    assert_eq!(conflict.status, 64);
    assert_eq!(
        conflict.refusal.issue.as_str(),
        Some("test_conflicting_destinations")
    );
    assert_eq!(
        resolve_output_destination(false, false).expect("stdout"),
        OutputDestination::Stdout
    );
    assert_eq!(
        resolve_output_destination(true, false).expect("single"),
        OutputDestination::SingleFile
    );
    assert_eq!(
        resolve_output_destination(false, true).expect("bundle"),
        OutputDestination::BundleDir
    );

    // Mutated invalid descriptor fails closed at negotiation time.
    let mut mutated = inline_caps.clone();
    mutated.test_emission = Some(TestEmissionCapabilities {
        version: 99,
        supported: true,
        layouts: vec![TestOutputLayout::Inline],
        supports_entryless_library: false,
        supports_test_only_inputs: false,
        manifest_filenames: Vec::new(),
    });
    let cfg_err = mutated
        .negotiate_test_emission(default_request())
        .expect_err("invalid mutated descriptor must fail closed");
    assert_eq!(cfg_err.status, 78);
    assert_eq!(
        cfg_err.refusal.issue.as_str(),
        Some("invalid_test_emission_capability")
    );
}
