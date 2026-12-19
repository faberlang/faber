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
