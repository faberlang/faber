//! External emitter capability negotiation tests for package provider carriage.

use faber_emitter_protocol::{Capabilities, HIR_SCHEMA, parse_refusals, unsupported_emission};

fn descriptor(extra_fields: &str) -> String {
    format!(
        r#"{{"protocol_version":1,"target":"wasm","description":"Wasm plugin","output_extension":"wasm","supports_package":true,"supports_build":true,"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]{extra_fields}}}"#
    )
}

#[test]
fn package_omit_local_providers_defaults_false_and_parses_explicit_booleans() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(!legacy.package_omit_local_providers);
    legacy.validate().expect("legacy descriptor validates");
    legacy.check_target("wasm").expect("target matches");

    let disabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_omit_local_providers":false"#))
            .expect("explicit false descriptor");
    assert!(!disabled.package_omit_local_providers);
    disabled.validate().expect("disabled descriptor validates");

    let enabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_omit_local_providers":true"#))
            .expect("explicit true descriptor");
    assert!(enabled.package_omit_local_providers);
    enabled.validate().expect("enabled descriptor validates");
    enabled.check_target("wasm").expect("target matches");
}

#[test]
fn package_omit_local_providers_rejects_non_boolean_and_preserves_schema_and_target_checks() {
    let invalid = serde_json::from_str::<Capabilities>(&descriptor(
        r#","package_omit_local_providers":"yes""#,
    ));
    assert!(
        invalid.is_err(),
        "non-boolean package_omit_local_providers must fail deserialization"
    );

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_omit_local_providers":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("descriptor with wrong HIR schema parses");
    assert!(mismatched.package_omit_local_providers);
    let err = mismatched
        .validate()
        .expect_err("schema mismatch must fail validation");
    assert!(
        err.contains("hir") && err.contains("schema version"),
        "{err}"
    );

    let compatible: Capabilities =
        serde_json::from_str(&descriptor(r#","package_omit_local_providers":true"#))
            .expect("compatible descriptor");
    let target_err = compatible
        .check_target("other")
        .expect_err("target mismatch must fail closed");
    assert!(target_err.contains("wasm"), "{target_err}");
}

#[test]
fn refusal_parsing_and_unsupported_emission_remain_intact() {
    let stderr = concat!(
        r#"{"kind":"refusal","category":"not_yet","target":"wasm","issue":"wasm_unsupported","shape":"kernel","message":"kernels are unsupported"}"#,
        "\n"
    );
    let (refusals, other) = parse_refusals(stderr);
    assert!(other.is_empty());
    assert_eq!(refusals.len(), 1);
    assert_eq!(refusals[0].category, "not_yet");
    assert_eq!(refusals[0].message, "kernels are unsupported");

    let diagnostic = unsupported_emission("wasm", Some(2), b"", stderr.as_bytes())
        .expect("structured target-bound not_yet refusal must decode");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::diagnostics::DiagnosticId::CodegenUnsupportedNotYet)
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "wasm")
    );
}

#[test]
fn package_compact_hir_defaults_false_and_is_independent_of_provider_omission() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(!legacy.package_compact_hir);
    assert!(!legacy.package_omit_local_providers);
    legacy.validate().expect("legacy descriptor validates");

    let with_unknown: Capabilities = serde_json::from_str(&descriptor(
        r#","package_compact_hir":true,"future_capability_flag":true,"future_meta":{"v":1}"#,
    ))
    .expect("unknown fields must be ignored cleanly");
    assert!(with_unknown.package_compact_hir);
    assert!(!with_unknown.package_omit_local_providers);
    with_unknown
        .validate()
        .expect("descriptor with unknown fields validates");

    for omit in [false, true] {
        for compact in [false, true] {
            let extra = format!(
                r#","package_omit_local_providers":{omit},"package_compact_hir":{compact}"#
            );
            let caps: Capabilities =
                serde_json::from_str(&descriptor(&extra)).expect("valid boolean combination");
            assert_eq!(caps.package_omit_local_providers, omit);
            assert_eq!(caps.package_compact_hir, compact);
            caps.validate().expect("combination validates");
            caps.check_target("wasm").expect("target matches");
        }
    }
}

#[test]
fn package_compact_hir_rejects_non_boolean_and_preserves_schema_and_target_checks() {
    let invalid =
        serde_json::from_str::<Capabilities>(&descriptor(r#","package_compact_hir":"yes""#));
    assert!(
        invalid.is_err(),
        "non-boolean package_compact_hir must fail deserialization"
    );

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_compact_hir":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("descriptor with wrong HIR schema parses");
    assert!(mismatched.package_compact_hir);
    let err = mismatched
        .validate()
        .expect_err("schema mismatch must fail validation");
    assert!(
        err.contains("hir") && err.contains("schema version"),
        "{err}"
    );

    let compatible: Capabilities =
        serde_json::from_str(&descriptor(r#","package_compact_hir":true"#))
            .expect("compatible descriptor");
    let target_err = compatible
        .check_target("other")
        .expect_err("target mismatch must fail closed");
    assert!(target_err.contains("wasm"), "{target_err}");
}

#[test]
fn package_bfab_versions_defaults_empty_and_negotiates_independently() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(legacy.package_bfab_versions.is_empty());
    assert_eq!(legacy.negotiate_package_bfab_version(), None);
    legacy.validate().expect("legacy descriptor validates");

    let future_only: Capabilities =
        serde_json::from_str(&descriptor(r#","package_bfab_versions":[2,99]"#))
            .expect("future-only BFAB descriptor parses");
    assert_eq!(future_only.package_bfab_versions, vec![2, 99]);
    assert_eq!(future_only.negotiate_package_bfab_version(), None);
    future_only
        .validate()
        .expect("future-only BFAB descriptor validates");

    let mixed: Capabilities =
        serde_json::from_str(&descriptor(r#","package_bfab_versions":[2,1,99]"#))
            .expect("mixed BFAB descriptor parses");
    assert_eq!(mixed.negotiate_package_bfab_version(), Some(1));

    for omit in [false, true] {
        for compact in [false, true] {
            let extra = format!(
                r#","package_omit_local_providers":{omit},"package_compact_hir":{compact},"package_bfab_versions":[1]"#
            );
            let caps: Capabilities =
                serde_json::from_str(&descriptor(&extra)).expect("valid combination");
            assert_eq!(caps.package_omit_local_providers, omit);
            assert_eq!(caps.package_compact_hir, compact);
            assert_eq!(caps.negotiate_package_bfab_version(), Some(1));
            caps.validate().expect("combination validates");
        }
    }

    let no_pkg = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":false,"package_bfab_versions":[1],"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
    );
    let no_pkg_caps: Capabilities = serde_json::from_str(&no_pkg).expect("no package caps");
    assert_eq!(no_pkg_caps.negotiate_package_bfab_version(), None);

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_bfab_versions":[1],"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("mismatched schema descriptor parses");
    assert_eq!(mismatched.negotiate_package_bfab_version(), Some(1));
    let err = mismatched
        .validate()
        .expect_err("schema mismatch must fail validation");
    assert!(
        err.contains("hir") && err.contains("schema version"),
        "{err}"
    );
}

#[test]
fn package_bfab_versions_rejects_malformed_types() {
    for bad in [
        r#","package_bfab_versions":true"#,
        r#","package_bfab_versions":"1""#,
        r#","package_bfab_versions":["1"]"#,
        r#","package_bfab_versions":[-1]"#,
        r#","package_bfab_versions":[70000]"#,
    ] {
        assert!(
            serde_json::from_str::<Capabilities>(&descriptor(bad)).is_err(),
            "malformed package_bfab_versions must fail deserialization: {bad}"
        );
    }
}

#[test]
fn package_module_digests_defaults_false_and_is_independent() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(!legacy.package_module_digests);
    legacy.validate().expect("legacy descriptor validates");

    let disabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_module_digests":false"#))
            .expect("explicit false descriptor");
    assert!(!disabled.package_module_digests);
    disabled.validate().expect("disabled descriptor validates");

    let enabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_module_digests":true"#))
            .expect("explicit true descriptor");
    assert!(enabled.package_module_digests);
    assert!(!enabled.package_omit_local_providers);
    assert!(!enabled.package_compact_hir);
    assert!(enabled.package_bfab_versions.is_empty());
    enabled.validate().expect("enabled descriptor validates");
    enabled.check_target("wasm").expect("target matches");

    let invalid =
        serde_json::from_str::<Capabilities>(&descriptor(r#","package_module_digests":"yes""#));
    assert!(
        invalid.is_err(),
        "non-boolean package_module_digests must fail deserialization"
    );

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_module_digests":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("descriptor with wrong HIR schema parses");
    assert!(mismatched.package_module_digests);
    assert!(
        mismatched.validate().is_err(),
        "schema mismatch must still fail validation"
    );
}
