//! Tests for HIR pass capability descriptor parsing, contract validation, and stage failures.

use std::path::PathBuf;

use crate::{
    HIR_SCHEMA, PROTOCOL_MAJOR, exit_status,
    pass::{
        HostHirIdentity, PASS_CAPABILITIES_VERB, PASS_ROLE, PASS_TRANSFORM_VERB, PassCapabilities,
        PassContractMismatchKind, PassDescriptorErrorKind, PassProviderIdentity, PassStageFailure,
        PassStageFailureKind, negotiate_pass_stage, validate_hir_unit_document,
    },
};

fn host() -> HostHirIdentity {
    HostHirIdentity::current()
}

fn valid_descriptor_json(name: &str, supports_package: bool, extra_fields: &str) -> String {
    let h = host();
    format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"{PASS_ROLE}","name":"{name}","supports_package":{supports_package},"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}{extra_fields}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    )
}

fn test_provider(name: &str) -> PassProviderIdentity {
    // Non-existent path proves negotiation never spawns or touches the binary.
    PassProviderIdentity::external(
        name,
        PathBuf::from(format!("/nonexistent/passes/faber-pass-{name}")),
    )
}

#[test]
fn pass_descriptor_valid_accepts_current_host_identity_and_defaults() {
    assert_eq!(PASS_CAPABILITIES_VERB, "capabilities");
    assert_eq!(PASS_TRANSFORM_VERB, "transform");
    assert_ne!(host().shape_hash, 0);

    let minimal = valid_descriptor_json("normalize-bounds", false, "");
    let parsed = PassCapabilities::parse_str(&minimal).expect("minimal pass descriptor parses");
    assert_eq!(parsed.protocol_version, PROTOCOL_MAJOR);
    assert_eq!(parsed.role, PASS_ROLE);
    assert_eq!(parsed.name, "normalize-bounds");
    assert_eq!(parsed.description, "");
    assert!(!parsed.supports_package);
    assert!(!parsed.deterministic, "deterministic must default to false");
    assert!(!parsed.cacheable, "cacheable must default to false");
    assert!(!parsed.is_cache_eligible());
    parsed
        .validate("normalize-bounds")
        .expect("minimal descriptor validates against host");

    let serde_parsed: PassCapabilities =
        serde_json::from_str(&minimal).expect("serde Deserialize parses identically");
    assert_eq!(parsed, serde_parsed);

    let full = valid_descriptor_json(
        "normalize-bounds",
        true,
        r#","description":"Normalize bounds","deterministic":true,"cacheable":true,"advisory":{"note":"ok"}"#,
    );
    let full_caps = PassCapabilities::parse_str(&full).expect("full pass descriptor parses");
    assert_eq!(full_caps.description, "Normalize bounds");
    assert!(full_caps.supports_package);
    assert!(full_caps.deterministic);
    assert!(full_caps.cacheable);
    assert!(full_caps.is_cache_eligible());
    full_caps
        .validate("normalize-bounds")
        .expect("full descriptor validates");

    // Cache eligibility requires both deterministic and cacheable.
    let det_only = PassCapabilities::parse_str(&valid_descriptor_json(
        "p",
        false,
        r#","deterministic":true"#,
    ))
    .expect("deterministic-only parses");
    assert!(det_only.deterministic);
    assert!(!det_only.cacheable);
    assert!(!det_only.is_cache_eligible());

    let cache_only =
        PassCapabilities::parse_str(&valid_descriptor_json("p", false, r#","cacheable":true"#))
            .expect("cacheable-only parses");
    assert!(!cache_only.deterministic);
    assert!(cache_only.cacheable);
    assert!(!cache_only.is_cache_eligible());
}

#[test]
fn pass_descriptor_rejects_emitter_descriptors_and_role_mismatch() {
    let emitter_json = format!(
        r#"{{"protocol_version":1,"target":"rust","description":"Rust emitter","output_extension":"rs","supports_package":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
    );
    let err = PassCapabilities::parse_str(&emitter_json)
        .expect_err("emitter descriptor must never be accepted as a pass");
    assert!(
        matches!(
            err.kind,
            PassDescriptorErrorKind::RoleMismatch
                | PassDescriptorErrorKind::EmitterFieldNotAllowed
                | PassDescriptorErrorKind::ExtraOrUnsupportedTier
        ),
        "unexpected error kind: {err:?}"
    );
    assert!(serde_json::from_str::<PassCapabilities>(&emitter_json).is_err());

    let h = host();
    for bad_role in ["emitter", "", "PASS", "transform", "lifter"] {
        let json = format!(
            r#"{{"protocol_version":1,"role":"{bad_role}","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
            h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
        );
        let err = PassCapabilities::parse_str(&json).expect_err("non-pass role must be rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::RoleMismatch,
            "{bad_role}"
        );
    }

    // Even with role=pass, emitter-only capability fields are forbidden.
    for emitter_field in [
        r#","target":"rust""#,
        r#","output_extension":"rs""#,
        r#","supports_build":true"#,
        r#","distinct_build_verb":true"#,
        r#","package_files_v1":true"#,
        r#","supports_run":true"#,
        r#","test_emission":{"version":1,"supported":false}"#,
    ] {
        let json = valid_descriptor_json("p", false, emitter_field);
        let err = PassCapabilities::parse_str(&json)
            .expect_err("emitter capability field must be rejected on pass descriptor");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::EmitterFieldNotAllowed,
            "{emitter_field}"
        );
    }
}

#[test]
fn pass_descriptor_rejects_bad_protocol_versions() {
    let h = host();
    for bad_version in ["0", "2", "99"] {
        let json = format!(
            r#"{{"protocol_version":{bad_version},"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
            h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
        );
        let err = PassCapabilities::parse_str(&json).expect_err("bad protocol version rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::BadProtocolVersion,
            "{bad_version}"
        );
    }

    let missing_version = format!(
        r#"{{"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    );
    let err = PassCapabilities::parse_str(&missing_version).expect_err("missing version rejected");
    assert_eq!(err.kind, PassDescriptorErrorKind::MissingRequiredField);

    let string_version = format!(
        r#"{{"protocol_version":"1","role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    );
    let err = PassCapabilities::parse_str(&string_version).expect_err("string version rejected");
    assert_eq!(err.kind, PassDescriptorErrorKind::MalformedJson);
}

#[test]
fn pass_descriptor_rejects_name_mismatch_and_invalid_names() {
    for bad_name in ["", "bad name", "bad/name", "bad.name", "pass:1"] {
        let json = valid_descriptor_json(bad_name, false, "");
        let err = PassCapabilities::parse_str(&json).expect_err("invalid pass name rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::InvalidPassName,
            "{bad_name}"
        );
    }

    // Exact match only: no aliases, underscore/hyphen equivalence, or case folding.
    let json = valid_descriptor_json("normalize-bounds", false, "");
    for requested in [
        "normalize_bounds",
        "Normalize-Bounds",
        "normalize",
        "bounds",
    ] {
        let failure = negotiate_pass_stage(
            2,
            requested,
            test_provider(requested),
            json.as_bytes(),
            false,
            host(),
        )
        .expect_err("mismatched pass name must fail closed");
        assert_eq!(failure.stage_index, 2);
        assert_eq!(failure.requested_pass, requested);
        assert_eq!(failure.kind, PassStageFailureKind::ContractMismatch);
        assert_eq!(failure.status, exit_status::CONFIG);
        assert_eq!(
            failure.expected_contract.as_deref(),
            Some(format!("name={requested}").as_str())
        );
        assert_eq!(
            failure.actual_contract.as_deref(),
            Some("name=normalize-bounds")
        );

        let caps = PassCapabilities::parse_str(&json).expect("parses");
        let mismatch = caps
            .validate(requested)
            .expect_err("validate rejects mismatch");
        assert_eq!(mismatch.kind, PassContractMismatchKind::PassNameMismatch);
    }
}

#[test]
fn pass_descriptor_rejects_extra_and_unsupported_tiers() {
    let h = host();
    for bad_tier in ["air", "mir", "lir", "kir", "ast", ""] {
        let bad_in = format!(
            r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"{bad_tier}","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
            h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
        );
        let err = PassCapabilities::parse_str(&bad_in).expect_err("bad input tier rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::ExtraOrUnsupportedTier,
            "input={bad_tier}"
        );

        let bad_out = format!(
            r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"{bad_tier}","schema_version":{},"shape_hash":"{}"}}}}"#,
            h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
        );
        let err = PassCapabilities::parse_str(&bad_out).expect_err("bad output tier rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::ExtraOrUnsupportedTier,
            "output={bad_tier}"
        );
    }

    for extra_tier_field in [
        r#","input_tiers":[{"tier":"hir","schema_version":1},{"tier":"mir","schema_version":2}]"#,
        r#","output_tiers":["mir"]"#,
        r#","tiers":["hir","lir"]"#,
        r#","extra_tiers":["air"]"#,
        r#","schema_versions":{"hir":184,"mir":2}"#,
    ] {
        let json = valid_descriptor_json("p", false, extra_tier_field);
        let err = PassCapabilities::parse_str(&json).expect_err("extra tier list rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::ExtraOrUnsupportedTier,
            "{extra_tier_field}"
        );
    }

    let missing_output = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash
    );
    let err = PassCapabilities::parse_str(&missing_output).expect_err("missing output rejected");
    assert_eq!(err.kind, PassDescriptorErrorKind::MissingRequiredField);

    let extra_contract_field = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}","extra_tier":"mir"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    );
    let err = PassCapabilities::parse_str(&extra_contract_field)
        .expect_err("extra contract field rejected");
    assert_eq!(err.kind, PassDescriptorErrorKind::UnknownContractField);
}

#[test]
fn pass_descriptor_rejects_schema_mismatch_and_shape_only_drift() {
    let h = host();
    let drifted_shape = h.shape_hash ^ 1;

    // Input schema drift.
    let bad_in_schema = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version + 1,
        h.shape_hash,
        h.schema_version,
        h.shape_hash
    );
    let mismatch = PassCapabilities::parse_str(&bad_in_schema)
        .expect("parses")
        .validate("p")
        .expect_err("input schema mismatch rejected");
    assert_eq!(mismatch.kind, PassContractMismatchKind::HirSchemaMismatch);

    // Output schema drift.
    let bad_out_schema = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version,
        h.shape_hash,
        h.schema_version.saturating_sub(1),
        h.shape_hash
    );
    let mismatch = PassCapabilities::parse_str(&bad_out_schema)
        .expect("parses")
        .validate("p")
        .expect_err("output schema mismatch rejected");
    assert_eq!(mismatch.kind, PassContractMismatchKind::HirSchemaMismatch);

    // Shape-only drift on input (same schema version, different decimal shape hash).
    let bad_in_shape = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{drifted_shape}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.schema_version, h.shape_hash
    );
    let mismatch = PassCapabilities::parse_str(&bad_in_shape)
        .expect("parses")
        .validate("p")
        .expect_err("input shape-only drift must fail closed");
    assert_eq!(
        mismatch.kind,
        PassContractMismatchKind::HirShapeHashMismatch
    );

    // Shape-only drift on output (same schema version, different decimal shape hash).
    let bad_out_shape = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{drifted_shape}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version
    );
    let mismatch = PassCapabilities::parse_str(&bad_out_shape)
        .expect("parses")
        .validate("p")
        .expect_err("output shape-only drift must fail closed");
    assert_eq!(
        mismatch.kind,
        PassContractMismatchKind::HirShapeHashMismatch
    );

    // Verify full 64-bit precision beyond IEEE-754 f64's 53-bit significand:
    // u64::MAX and u64::MAX - 1 collapse to the same f64, so they MUST remain distinct.
    let precise_host = HostHirIdentity {
        protocol_version: PROTOCOL_MAJOR,
        schema_version: HIR_SCHEMA,
        shape_hash: u64::MAX,
    };
    let max_json = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        HIR_SCHEMA,
        u64::MAX,
        HIR_SCHEMA,
        u64::MAX
    );
    PassCapabilities::parse_str(&max_json)
        .expect("u64::MAX parses")
        .validate_with_host("p", precise_host)
        .expect("exact u64::MAX matches");

    let off_by_one_json = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        HIR_SCHEMA,
        u64::MAX - 1,
        HIR_SCHEMA,
        u64::MAX
    );
    let mismatch = PassCapabilities::parse_str(&off_by_one_json)
        .expect("u64::MAX - 1 parses")
        .validate_with_host("p", precise_host)
        .expect_err("1-ULP difference above 2^53 must not round away");
    assert_eq!(
        mismatch.kind,
        PassContractMismatchKind::HirShapeHashMismatch
    );
}

#[test]
fn pass_descriptor_rejects_non_decimal_and_invalid_shape_strings() {
    let h = host();
    let bad_shapes = [
        // JSON non-strings (numbers, float, bool, null)
        "123",
        "8636301201451487047",
        "123.0",
        "true",
        "null",
        // Invalid string formats
        r#""""#,
        r#""00""#,
        r#""0123""#,
        r#""+123""#,
        r#""-1""#,
        r#""0x1234""#,
        r#""123.0""#,
        r#"" 123""#,
        r#""123 ""#,
        r#""18446744073709551616""#, // u64::MAX + 1
    ];

    for bad_shape in bad_shapes {
        let bad_in = format!(
            r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":{bad_shape}}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
            h.schema_version, h.schema_version, h.shape_hash
        );
        let err = PassCapabilities::parse_str(&bad_in).expect_err("invalid input shape rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::InvalidShapeHash,
            "input shape={bad_shape}"
        );

        let bad_out = format!(
            r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":{bad_shape}}}}}"#,
            h.schema_version, h.shape_hash, h.schema_version
        );
        let err = PassCapabilities::parse_str(&bad_out).expect_err("invalid output shape rejected");
        assert_eq!(
            err.kind,
            PassDescriptorErrorKind::InvalidShapeHash,
            "output shape={bad_shape}"
        );
    }

    // Canonical zero string is syntactically valid decimal u64 (though rejected against nonzero host hash).
    let zero_shape = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"0"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"0"}}}}"#,
        h.schema_version, h.schema_version
    );
    let parsed = PassCapabilities::parse_str(&zero_shape).expect("zero string parses");
    assert_eq!(parsed.input.shape_hash, 0);
    let mismatch = parsed
        .validate("p")
        .expect_err("zero hash fails host check");
    assert_eq!(
        mismatch.kind,
        PassContractMismatchKind::HirShapeHashMismatch
    );
}

#[test]
fn pass_descriptor_rejects_malformed_json_and_duplicate_keys() {
    let h = host();
    for malformed in [
        "",
        "{",
        "[]",
        "null",
        &format!("{} []", valid_descriptor_json("p", false, "")),
        &valid_descriptor_json("p", false, r#","supports_package":"yes""#),
        &valid_descriptor_json("p", false, r#","deterministic":"true""#),
        &valid_descriptor_json("p", false, r#","cacheable":1"#),
    ] {
        assert!(
            PassCapabilities::parse_str(malformed).is_err(),
            "malformed input must fail: {malformed}"
        );
    }

    // Missing required supports_package.
    let missing_pkg = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    );
    let err = PassCapabilities::parse_str(&missing_pkg).expect_err("missing supports_package");
    assert_eq!(err.kind, PassDescriptorErrorKind::MissingRequiredField);

    // Duplicate keys at top level, inside input/output, and inside nested advisory objects.
    let dup_top = valid_descriptor_json("p", false, r#","name":"p""#);
    assert_eq!(
        PassCapabilities::parse_str(&dup_top)
            .expect_err("duplicate top-level key rejected")
            .kind,
        PassDescriptorErrorKind::DuplicateKey
    );

    let dup_input = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    );
    assert_eq!(
        PassCapabilities::parse_str(&dup_input)
            .expect_err("duplicate input key rejected")
            .kind,
        PassDescriptorErrorKind::DuplicateKey
    );

    let dup_output = format!(
        r#"{{"protocol_version":1,"role":"pass","name":"p","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}","shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash, h.shape_hash
    );
    assert_eq!(
        PassCapabilities::parse_str(&dup_output)
            .expect_err("duplicate output key rejected")
            .kind,
        PassDescriptorErrorKind::DuplicateKey
    );

    let dup_nested = valid_descriptor_json("p", false, r#","advisory":{"k":1,"k":2}"#);
    assert_eq!(
        PassCapabilities::parse_str(&dup_nested)
            .expect_err("duplicate nested advisory key rejected")
            .kind,
        PassDescriptorErrorKind::DuplicateKey
    );
}

#[test]
fn pass_descriptor_package_route_and_stage_failure_with_refusals() {
    let unit_only = valid_descriptor_json("inline-pass", false, "");
    let provider = test_provider("inline-pass");

    let admitted = negotiate_pass_stage(
        0,
        "inline-pass",
        provider.clone(),
        unit_only.as_bytes(),
        false,
        host(),
    )
    .expect("unit route admitted");
    assert!(!admitted.supports_package);

    let pkg_refused = negotiate_pass_stage(
        1,
        "inline-pass",
        provider.clone(),
        unit_only.as_bytes(),
        true,
        host(),
    )
    .expect_err("package route must fail when supports_package is false");
    assert_eq!(pkg_refused.stage_index, 1);
    assert_eq!(pkg_refused.requested_pass, "inline-pass");
    assert_eq!(pkg_refused.provider, provider);
    assert_eq!(pkg_refused.kind, PassStageFailureKind::ContractMismatch);
    assert_eq!(pkg_refused.status, exit_status::UNAVAILABLE);
    assert_eq!(
        pkg_refused.expected_contract.as_deref(),
        Some("supports_package=true")
    );
    assert_eq!(
        pkg_refused.actual_contract.as_deref(),
        Some("supports_package=false")
    );

    let pkg_ok = valid_descriptor_json("pkg-pass", true, "");
    negotiate_pass_stage(
        0,
        "pkg-pass",
        test_provider("pkg-pass"),
        pkg_ok.as_bytes(),
        true,
        host(),
    )
    .expect("package route admitted when supports_package=true");

    // Refusal parsing reuses crate::parse_refusals and exit_status.
    let stderr = concat!(
        r#"{"kind":"refusal","category":"not_yet","target":"pkg-pass","issue":"pkg_pass_unsupported","shape":"kernel","message":"kernels unsupported in pass"}"#,
        "\n",
        "trace: stage detail\n"
    );
    let stage_refusal = PassStageFailure::from_stderr(
        3,
        "pkg-pass",
        test_provider("pkg-pass"),
        Some(exit_status::DATA_ERROR),
        stderr,
    );
    assert_eq!(stage_refusal.stage_index, 3);
    assert_eq!(stage_refusal.kind, PassStageFailureKind::Refusal);
    assert_eq!(stage_refusal.status, exit_status::DATA_ERROR);
    assert_eq!(stage_refusal.refusals.len(), 1);
    assert_eq!(stage_refusal.stderr_lines, vec!["trace: stage detail"]);
    let failure = stage_refusal.to_failure();
    assert_eq!(failure.status, exit_status::DATA_ERROR);
    assert!(failure.rendered);
    assert!(failure.message.contains("kernels unsupported in pass"));

    let invalid_out = PassStageFailure::invalid_output(
        2,
        "pkg-pass",
        test_provider("pkg-pass"),
        "valid HIR artifact",
        "corrupt arena",
        "post-pass validation rejected HIR output",
    );
    assert_eq!(invalid_out.kind, PassStageFailureKind::InvalidOutput);
    assert_eq!(invalid_out.status, exit_status::DATA_ERROR);
    assert!(invalid_out.to_string().contains("stage 2"));
}

#[test]
fn pass_descriptor_unit_framing_validates_single_sexp_hir() {
    let valid = "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(artifact (header 181 1))\n";
    let (header, body) = validate_hir_unit_document(valid).expect("valid HIR unit document");
    assert_eq!(header.as_deref(), Some("locale = \"en\"\n\n"));
    assert!(body.contains("(artifact"));

    let stamped = "+++ sexp hir sha256:0123456789abcdef\n(hir)\n";
    let (_, stamped_body) = validate_hir_unit_document(stamped).expect("stamped HIR unit document");
    assert_eq!(stamped_body, "(hir)\n");

    for bad in [
        "+++ toml\nlocale = \"en\"\n",
        "+++ sexp hir\n   \n",
        "+++ sexp hir\n(a)\n+++ sexp hir\n(b)\n",
        "+++ sexp hir\n(a)\n+++ sexp mir\n(m)\n",
        "+++ sexp air\n(a)\n",
        "+++ sexp lir\n(l)\n",
        "+++ sexp kir\n(k)\n",
    ] {
        assert!(
            validate_hir_unit_document(bad).is_err(),
            "invalid unit framing must fail: {bad}"
        );
    }
}
