//! End-to-end tests for explicit out-of-place dual-document export and stripping (`#363`).

use std::fs;
use std::path::Path;

use radix_hir_fhir::{ProviderCarriageEntryWire, decode_sexp, encode_sexp};
use radix_module::codegen::Target;
use radix_module::driver::{
    AnalyzeRequest, Config, Session, analyze_source, analyze_source_forced,
    portable_hir_freshness_stamp, portable_hir_interface_digest, portable_hir_payload_digest,
    split_frontmatter,
};
use radix_module::hir::serialize::from_analyzed;
use radix_module::program::{analyze_prepared_program_path, prepare_program_module};
use tempfile::TempDir;

use super::{
    ArtifactTier, CachedHirCandidate, CachedHirPayload, DualExportOptions, DualExportRefusal,
    DualExportRouteStatus, HirInitMode, OriginalBytesRetention, PayloadDigest,
    ProjectionOutputMode, ProjectionRefusalReason, ProviderCarriageMode, ReversalMetadata,
    Sha256Hex, SignedInputPolicy, TierPolicy, TierProfile, dual_export_support_matrix,
    export_dual_document_to_path, project_dual_document, strip_dual_document,
    strip_dual_document_to_path,
};
use crate::ir_cache::PayloadEncoding;

fn neutral_session() -> Session {
    Session::new(Config::default().with_target(Target::HirFhir))
}

fn neutral_hir_profile() -> TierProfile {
    TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    }
}

fn encode_neutral_hir_sexp(session: &Session, name: &str, source: &str) -> String {
    let unit = analyze_source_forced(session, name, source, AnalyzeRequest::default())
        .expect("analyze neutral source");
    let artifact = from_analyzed(&unit, "", name);
    assert!(
        !artifact.portable_policy.is_empty(),
        "neutral unit must certify portable_policy: diagnostics={:?}",
        unit.diagnostics
    );
    encode_sexp(&artifact).expect("encode neutral HIR sexp")
}

fn format_ir_only_fab(payload: &str) -> String {
    let digest = portable_hir_payload_digest(payload);
    format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:{digest}\n{payload}")
}

fn append_v1_signature(unsigned: &str, eol: &str, digest_hex: &str) -> String {
    let payload = format!(
        "version = 1{eol}key = \"test-key\"{eol}role = \"publisher\"{eol}created = \"2026-12-19T17:00:00Z\"{eol}signature = \"AAAA\"{eol}"
    );
    format!("{unsigned}{eol}+++ signature ed25519 sha256:{digest_hex}{eol}{payload}")
}

fn list_dir_entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("read_dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[test]
fn support_matrix_reports_supported_and_unsupported_routes_explicitly() {
    let matrix = dual_export_support_matrix();
    let find = |tier: Option<ArtifactTier>, route: &str| {
        matrix
            .iter()
            .find(|entry| entry.tier == tier && entry.command_route == route)
            .expect("route entry present")
            .status
    };
    assert_eq!(
        find(Some(ArtifactTier::Hir), "dual_export_out_of_place"),
        DualExportRouteStatus::Supported
    );
    assert_eq!(
        find(Some(ArtifactTier::Hir), "dual_strip_out_of_place"),
        DualExportRouteStatus::Supported
    );
    for unsupported_tier in [
        ArtifactTier::Iface,
        ArtifactTier::Air,
        ArtifactTier::Mir,
        ArtifactTier::Kir,
        ArtifactTier::Lir,
    ] {
        assert!(matches!(
            find(Some(unsupported_tier), "dual_export_out_of_place"),
            DualExportRouteStatus::Unsupported { .. }
        ));
    }
    assert!(matches!(
        find(
            Some(ArtifactTier::Hir),
            "dual_export_omitted_provider_reduced"
        ),
        DualExportRouteStatus::Unsupported { .. }
    ));
    assert!(matches!(
        find(None, "dual_export_in_place"),
        DualExportRouteStatus::Unsupported { .. }
    ));
}

#[test]
fn j1_neutral_byte_fixtures_round_trip_and_validate_via_portable_hir_loader() {
    let session = neutral_session();
    let profile = neutral_hir_profile();
    let req = AnalyzeRequest::default();

    let cases: [(&str, &[u8], bool); 9] = [
        ("lf_single", b"main {}\n", false),
        ("lf_trailing_blank", b"main {}\n\n", false),
        ("no_final_newline", b"main {}", false),
        ("crlf_single", b"main {}\r\n", false),
        ("crlf_trailing_blank", b"main {}\r\n\r\n", false),
        (
            "crlf_no_final_newline",
            b"fn id(signed x) \xe2\x86\x92 int { return x }\r\nmain {\r\n    id(1)\r\n}",
            false,
        ),
        ("leading_comment", b"# leading comment\nmain {}\n", false),
        (
            "utf8_literal",
            "fn id(string s) → string { return s }\nmain {\n    id(«αβγ — café»)\n}\n".as_bytes(),
            false,
        ),
        (
            "existing_non_ir_and_mir_sections",
            b"+++ faber\nmain {}\n\n+++ text stdout\nhi\n\n+++ sexp mir\n(mir)\n",
            false,
        ),
    ];

    for (label, authored_bytes, allow_replace) in cases {
        let authored_text = std::str::from_utf8(authored_bytes).expect("utf8 fixture");
        let sexp = encode_neutral_hir_sexp(&session, &format!("{label}.fab"), authored_text);
        let ir_only_doc = format_ir_only_fab(&sexp);
        let expected_digest = PayloadDigest::compute(ir_only_doc.as_bytes(), PayloadEncoding::Text);

        let options = DualExportOptions {
            allow_replace_existing: allow_replace,
            ..DualExportOptions::out_of_place_default()
        };
        let out = project_dual_document(&super::DualExportRequest {
            session: &session,
            analyze_request: &req,
            source_name: &format!("{label}.fab"),
            authored_bytes,
            candidate: CachedHirCandidate {
                profile: &profile,
                payload: CachedHirPayload::IrOnlyDocument(ir_only_doc.as_bytes()),
                expected_payload_digest: Some(&expected_digest),
                recorded_freshness_stamp: None,
            },
            options,
        })
        .unwrap_or_else(|err| panic!("{label}: project failed: {err}"));

        assert!(!out.stripped_signatures_from_copy, "{label}");
        assert!(out.portable_policy.starts_with("neutral-v1:"), "{label}");

        // Validate projected dual document with real frontmatter splitter and portable_hir loader.
        let merged_str = std::str::from_utf8(&out.merged_bytes).expect("utf8 merged");
        let split = split_frontmatter(merged_str)
            .unwrap_or_else(|err| panic!("{label}: split_frontmatter failed: {err}"));
        assert!(split.has_program, "{label}");
        let hir_section = split.hir_section().expect("hir section present");
        assert_eq!(
            hir_section.digest,
            Some(out.freshness_stamp.as_str()),
            "{label}"
        );
        let recomputed = portable_hir_freshness_stamp(split.body, &[]);
        assert_eq!(out.freshness_stamp.as_str(), recomputed, "{label}");

        // Real driver load of the dual document succeeds and produces matching HIR.
        let fresh = analyze_source_forced(
            &session,
            &format!("{label}.fab"),
            authored_text,
            req.clone(),
        )
        .unwrap_or_else(|err| panic!("{label}: fresh analyze failed: {err:?}"));
        let loaded = analyze_source(&session, &format!("{label}.fab"), merged_str, req.clone())
            .unwrap_or_else(|err| panic!("{label}: dual analyze_source failed: {err:?}"));
        assert_eq!(loaded.hir, fresh.hir, "{label}");

        // Stripping without reversal metadata fails closed.
        let no_meta = strip_dual_document(&out.merged_bytes, None)
            .expect_err("must refuse strip without reversal metadata");
        assert!(
            matches!(
                no_meta,
                DualExportRefusal::Projection(
                    ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. }
                )
            ),
            "{label}: {no_meta:?}"
        );

        // Stripping with reversal metadata (including JSON round-trip) restores exact bytes.
        let meta_json = serde_json::to_string(&out.reversal).expect("serialize reversal");
        let decoded_meta: ReversalMetadata =
            serde_json::from_str(&meta_json).expect("deserialize reversal");
        let restored = strip_dual_document(&out.merged_bytes, Some(&decoded_meta))
            .unwrap_or_else(|err| panic!("{label}: strip failed: {err}"));
        assert_eq!(restored.as_slice(), authored_bytes, "{label}");
    }
}

#[test]
fn replacing_existing_hir_section_requires_retention_and_restores_exact_original_bytes() {
    let session = neutral_session();
    let profile = neutral_hir_profile();
    let req = AnalyzeRequest::default();

    let old_stamp = "aa".repeat(32);
    let authored = format!("+++ faber\nmain {{}}\n\n+++ sexp hir sha256:{old_stamp}\n(hir-old)\n");
    let sexp = encode_neutral_hir_sexp(&session, "replace.fab", "main {}\n");
    let candidate = CachedHirCandidate {
        profile: &profile,
        payload: CachedHirPayload::RawHirSexp(&sexp),
        expected_payload_digest: None,
        recorded_freshness_stamp: None,
    };

    // Refused by default when allow_replace_existing = false.
    let refused_default = project_dual_document(&super::DualExportRequest {
        session: &session,
        analyze_request: &req,
        source_name: "replace.fab",
        authored_bytes: authored.as_bytes(),
        candidate,
        options: DualExportOptions::out_of_place_default(),
    })
    .expect_err("replacement disabled by default");
    assert_eq!(
        refused_default,
        DualExportRefusal::Projection(ProjectionRefusalReason::ExistingSectionReplacementRefused {
            tier: ArtifactTier::Hir
        })
    );

    // Refused when retention omits replaced original bytes.
    let refused_boundary = project_dual_document(&super::DualExportRequest {
        session: &session,
        analyze_request: &req,
        source_name: "replace.fab",
        authored_bytes: authored.as_bytes(),
        candidate,
        options: DualExportOptions {
            allow_replace_existing: true,
            retention: OriginalBytesRetention::BoundaryOnly,
            ..DualExportOptions::out_of_place_default()
        },
    })
    .expect_err("BoundaryOnly cannot restore replaced section");
    assert!(matches!(
        refused_boundary,
        DualExportRefusal::Projection(
            ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. }
        )
    ));

    // Succeeds with ReplacedAndBoundary and restores the exact old section and stamp.
    let out = project_dual_document(&super::DualExportRequest {
        session: &session,
        analyze_request: &req,
        source_name: "replace.fab",
        authored_bytes: authored.as_bytes(),
        candidate,
        options: DualExportOptions {
            allow_replace_existing: true,
            retention: OriginalBytesRetention::ReplacedAndBoundary,
            ..DualExportOptions::out_of_place_default()
        },
    })
    .expect("replace with retained bytes");

    let merged_str = std::str::from_utf8(&out.merged_bytes).expect("utf8");
    analyze_source(&session, "replace.fab", merged_str, req).expect("real load succeeds");
    assert_eq!(
        strip_dual_document(&out.merged_bytes, Some(&out.reversal)).expect("restore exact"),
        authored.as_bytes()
    );
}

#[test]
fn provider_change_invalidates_projected_dual_document_and_missing_provider_refuses() {
    let dir = TempDir::new().expect("tempdir");
    let provider_path = dir.path().join("provider.fab");
    let main_path = dir.path().join("main.fab");
    let dual_path = dir.path().join("main.dual.fab");
    let stripped_path = dir.path().join("main.stripped.fab");

    fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → signed {\n    return x + x\n}\n",
    )
    .expect("write provider");
    let authored = "import from \"./provider\" let provider\nfn compute() → signed { return provider.double(21) }\nmain { compute() }\n";
    fs::write(&main_path, authored).expect("write main");

    let session = neutral_session();
    let prepared = prepare_program_module(&main_path, authored, &session).expect("prepare main");
    let provider_iface = prepared
        .contract
        .file_interfaces
        .get("provider")
        .expect("provider interface")
        .clone();
    let original =
        analyze_prepared_program_path(&session, &main_path, authored).expect("analyze prepared");
    let artifact = from_analyzed(&original, "", "main.fab");
    let sexp = encode_sexp(&artifact).expect("encode with provider");
    let profile = neutral_hir_profile();
    let req = AnalyzeRequest {
        contract: prepared.contract.clone(),
        ..AnalyzeRequest::default()
    };

    let out = export_dual_document_to_path(
        &main_path,
        &dual_path,
        &session,
        &req,
        CachedHirCandidate {
            profile: &profile,
            payload: CachedHirPayload::RawHirSexp(&sexp),
            expected_payload_digest: None,
            recorded_freshness_stamp: None,
        },
        DualExportOptions::out_of_place_default(),
    )
    .expect("export dual with provider");

    // Authored source file untouched.
    assert_eq!(
        fs::read(&main_path).expect("read main"),
        authored.as_bytes()
    );
    let dual_text = fs::read_to_string(&dual_path).expect("read dual");
    let hit = analyze_prepared_program_path(&session, &dual_path, &dual_text)
        .expect("fresh dual document loads cleanly");
    assert_eq!(hit.hir, original.hir);

    // Strip out of place restores exact original bytes without touching dual_path.
    let restored = strip_dual_document_to_path(&dual_path, &stripped_path, Some(&out.reversal))
        .expect("strip out of place");
    assert_eq!(restored.as_slice(), authored.as_bytes());
    assert_eq!(
        fs::read(&stripped_path).expect("read stripped"),
        authored.as_bytes()
    );
    assert_eq!(
        fs::read_to_string(&dual_path).expect("dual intact"),
        dual_text
    );

    // Change provider exported interface -> dual document becomes stale.
    let old_iface_digest = portable_hir_interface_digest("./provider", &provider_iface);
    let old_stamp = portable_hir_freshness_stamp(authored, &[old_iface_digest]);
    assert_eq!(out.freshness_stamp.as_str(), old_stamp);

    fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → float {\n    return 42.0\n}\n",
    )
    .expect("write updated provider");
    let updated_session = neutral_session();
    let updated_prepared =
        prepare_program_module(&main_path, authored, &updated_session).expect("prepare updated");
    let updated_req = AnalyzeRequest {
        contract: updated_prepared.contract,
        ..AnalyzeRequest::default()
    };

    // Exporting with old recorded stamp fails closed as StaleCacheEntry.
    let stale_err = project_dual_document(&super::DualExportRequest {
        session: &updated_session,
        analyze_request: &updated_req,
        source_name: "main.fab",
        authored_bytes: authored.as_bytes(),
        candidate: CachedHirCandidate {
            profile: &profile,
            payload: CachedHirPayload::RawHirSexp(&sexp),
            expected_payload_digest: None,
            recorded_freshness_stamp: Some(&out.freshness_stamp),
        },
        options: DualExportOptions::out_of_place_default(),
    })
    .expect_err("stale recorded stamp must be refused");
    assert!(matches!(
        stale_err,
        DualExportRefusal::StaleCacheEntry { .. }
    ));

    // Real driver with malformed body proves the old dual document stamp is rejected on load.
    let poisoned_dual = dual_text.replacen(
        "fn compute() → signed { return provider.double(21) }",
        "not valid !",
        1,
    );
    let session_miss = neutral_session();
    assert!(
        analyze_prepared_program_path(&session_miss, &dual_path, &poisoned_dual).is_err(),
        "changed provider interface must reject stale dual document cache hit"
    );

    // Missing carried provider (reduced/omitted) inside IncludeCarried payload fails closed.
    let mut stripped_artifact = decode_sexp(&sexp).expect("decode sexp");
    stripped_artifact.provider_units.clear();
    let stripped_sexp = encode_sexp(&stripped_artifact).expect("encode stripped");
    let missing_err = project_dual_document(&super::DualExportRequest {
        session: &session,
        analyze_request: &req,
        source_name: "main.fab",
        authored_bytes: authored.as_bytes(),
        candidate: CachedHirCandidate {
            profile: &profile,
            payload: CachedHirPayload::RawHirSexp(&stripped_sexp),
            expected_payload_digest: None,
            recorded_freshness_stamp: None,
        },
        options: DualExportOptions::out_of_place_default(),
    })
    .expect_err("missing carried provider must be refused");
    assert!(matches!(
        missing_err,
        DualExportRefusal::MissingOrFailedProvider { ref import_path, .. } if import_path == "./provider"
    ));

    // Failed carried provider entry fails closed.
    let mut failed_artifact = decode_sexp(&sexp).expect("decode sexp");
    failed_artifact.provider_units.insert(
        "./provider".to_owned(),
        ProviderCarriageEntryWire::Failed {
            message: "provider error".to_owned(),
        },
    );
    let failed_sexp = encode_sexp(&failed_artifact).expect("encode failed");
    let failed_err = project_dual_document(&super::DualExportRequest {
        session: &session,
        analyze_request: &req,
        source_name: "main.fab",
        authored_bytes: authored.as_bytes(),
        candidate: CachedHirCandidate {
            profile: &profile,
            payload: CachedHirPayload::RawHirSexp(&failed_sexp),
            expected_payload_digest: None,
            recorded_freshness_stamp: None,
        },
        options: DualExportOptions::out_of_place_default(),
    })
    .expect_err("failed carried provider must be refused");
    assert!(matches!(
        failed_err,
        DualExportRefusal::MissingOrFailedProvider { .. }
    ));
}

#[test]
fn signed_document_is_refused_by_default_and_never_copies_invalidated_signature() {
    let dir = TempDir::new().expect("tempdir");
    let source_path = dir.path().join("signed.fab");
    let output_path = dir.path().join("signed.dual.fab");

    // Exact v1 byte vector from docs/design/document-signing-v1.md §1.4.
    let unsigned = "main {}\n";
    let unsigned_sha = "a75839bee76cc0df4a453a5c9347dfc6708b61116032afc27266a6ad9759d6c1";
    let signed = append_v1_signature(unsigned, "\n", unsigned_sha);
    fs::write(&source_path, &signed).expect("write signed source");

    let session = neutral_session();
    let profile = neutral_hir_profile();
    let req = AnalyzeRequest::default();
    let sexp = encode_neutral_hir_sexp(&session, "signed.fab", unsigned);
    let candidate = CachedHirCandidate {
        profile: &profile,
        payload: CachedHirPayload::RawHirSexp(&sexp),
        expected_payload_digest: None,
        recorded_freshness_stamp: None,
    };

    // Default refuses signed input and writes NO output file.
    let refused = export_dual_document_to_path(
        &source_path,
        &output_path,
        &session,
        &req,
        candidate,
        DualExportOptions::out_of_place_default(),
    )
    .expect_err("signed document must be refused by default");
    assert!(matches!(
        refused,
        DualExportRefusal::Projection(ProjectionRefusalReason::SignedInputRefused {
            signature_count: 1,
            ..
        })
    ));
    assert!(!output_path.exists());
    assert_eq!(list_dir_entries(dir.path()), ["signed.fab"]);
    assert_eq!(
        fs::read_to_string(&source_path).expect("read signed"),
        signed
    );

    // Signature carryover is unconditionally forbidden.
    let carryover = project_dual_document(&super::DualExportRequest {
        session: &session,
        analyze_request: &req,
        source_name: "signed.fab",
        authored_bytes: signed.as_bytes(),
        candidate,
        options: DualExportOptions {
            signed_input_policy: SignedInputPolicy::AllowUnsignedOutOfPlaceCopy,
            carry_existing_signature: true,
            ..DualExportOptions::out_of_place_default()
        },
    })
    .expect_err("carryover must be forbidden");
    assert_eq!(
        carryover,
        DualExportRefusal::Projection(ProjectionRefusalReason::SignatureCarryoverForbidden)
    );

    // Explicit unsigned out-of-place copy drops the trailer and retains exact reversal bytes.
    let copy = export_dual_document_to_path(
        &source_path,
        &output_path,
        &session,
        &req,
        candidate,
        DualExportOptions {
            signed_input_policy: SignedInputPolicy::AllowUnsignedOutOfPlaceCopy,
            retention: OriginalBytesRetention::ReplacedAndBoundary,
            ..DualExportOptions::out_of_place_default()
        },
    )
    .expect("unsigned out-of-place copy succeeds");
    assert!(copy.stripped_signatures_from_copy);
    let copy_text = fs::read_to_string(&output_path).expect("read unsigned copy");
    assert!(!copy_text.contains("+++ signature"));
    assert_eq!(
        fs::read_to_string(&source_path).expect("source intact"),
        signed
    );
    assert_eq!(
        strip_dual_document(&copy.merged_bytes, Some(&copy.reversal))
            .expect("restore exact signed"),
        signed.as_bytes()
    );
}

#[test]
fn widened_non_neutral_wrong_carriage_stale_and_aliased_paths_fail_closed_without_partial_output() {
    let dir = TempDir::new().expect("tempdir");
    let source_path = dir.path().join("unit.fab");
    let out_path = dir.path().join("unit.dual.fab");
    let authored = "main {}\n";
    fs::write(&source_path, authored).expect("write source");

    let session = neutral_session();
    let profile = neutral_hir_profile();
    let req = AnalyzeRequest::default();
    let sexp = encode_neutral_hir_sexp(&session, "unit.fab", authored);
    let valid_candidate = CachedHirCandidate {
        profile: &profile,
        payload: CachedHirPayload::RawHirSexp(&sexp),
        expected_payload_digest: None,
        recorded_freshness_stamp: None,
    };

    // 1. Widened HIR refused.
    let widened_profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: true,
            init_mode: HirInitMode::Eager,
        },
    };
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                profile: &widened_profile,
                ..valid_candidate
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::WidenedHirRefused { .. })
    ));

    // 2. Non-eager init mode refused.
    let deferred_profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::DeferredImportedPrefix,
        },
    };
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                profile: &deferred_profile,
                ..valid_candidate
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::NonNeutralPolicy { .. })
    ));

    // 3. Omitted-provider reduced carriage refused.
    let omitted_profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    };
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                profile: &omitted_profile,
                ..valid_candidate
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::WrongProviderCarriage {
            expected: ProviderCarriageMode::IncludeCarried,
            found: ProviderCarriageMode::OmitCarried,
            ..
        })
    ));

    // 4. Non-HIR tier refused.
    let air_profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Air {
            transform_profile: "canonical".to_owned(),
        },
    };
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                profile: &air_profile,
                ..valid_candidate
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::UnsupportedTier {
            tier: ArtifactTier::Air,
            ..
        })
    ));

    // 5. Non-neutral producer artifact (empty portable_policy) refused.
    let permissive = Session::new(
        Config::default()
            .with_target(Target::HirFhir)
            .with_defer_imported_praefixum(),
    );
    let non_neutral_unit =
        analyze_source_forced(&permissive, "unit.fab", authored, AnalyzeRequest::default())
            .expect("analyze permissive");
    let non_neutral_sexp =
        encode_sexp(&from_analyzed(&non_neutral_unit, "", "unit.fab")).expect("encode");
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                profile: &profile,
                payload: CachedHirPayload::RawHirSexp(&non_neutral_sexp),
                expected_payload_digest: None,
                recorded_freshness_stamp: None,
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::NonNeutralPolicy { .. })
    ));

    // 6. Non-neutral session refused.
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &permissive,
            &req,
            valid_candidate,
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::NonNeutralPolicy { .. })
    ));

    // 7. Authored document with +++ toml frontmatter refused (non-neutral frontmatter override).
    let fm_source = dir.path().join("with_toml.fab");
    fs::write(
        &fm_source,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
    )
    .expect("write frontmatter source");
    assert!(matches!(
        export_dual_document_to_path(
            &fm_source,
            &out_path,
            &session,
            &req,
            valid_candidate,
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::NonNeutralPolicy { .. })
    ));

    // 8. Stale recorded freshness stamp refused.
    let stale_stamp = Sha256Hex::parse("test.stale", "00".repeat(32)).expect("valid sha256");
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                recorded_freshness_stamp: Some(&stale_stamp),
                ..valid_candidate
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::StaleCacheEntry { .. })
    ));

    // 9. Bad payload digest, bad section marker digest, and WASM magic bytes refused.
    let wrong_digest = PayloadDigest::compute(b"wrong", PayloadEncoding::Text);
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                expected_payload_digest: Some(&wrong_digest),
                ..valid_candidate
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::CachedPayloadDigestMismatch { .. })
    ));

    let bad_section_doc = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:{}\n{sexp}",
        "ff".repeat(32)
    );
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                profile: &profile,
                payload: CachedHirPayload::IrOnlyDocument(bad_section_doc.as_bytes()),
                expected_payload_digest: None,
                recorded_freshness_stamp: None,
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::SectionPayloadDigestMismatch { .. })
    ));

    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            CachedHirCandidate {
                profile: &profile,
                payload: CachedHirPayload::IrOnlyDocument(b"\0asm\x01\x00\x00\x00"),
                expected_payload_digest: None,
                recorded_freshness_stamp: None,
            },
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::InvalidCachedHirPayload { .. })
    ));

    // 10. In-place option and output path aliasing (exact, dot-dot, symlink, hard link) refused.
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &out_path,
            &session,
            &req,
            valid_candidate,
            DualExportOptions {
                output_mode: ProjectionOutputMode::InPlace,
                ..DualExportOptions::out_of_place_default()
            },
        ),
        Err(DualExportRefusal::Projection(
            ProjectionRefusalReason::InPlaceMutationRefused { .. }
        ))
    ));
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &source_path,
            &session,
            &req,
            valid_candidate,
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::OutputPathMatchesSource { .. })
    ));
    let subdir = dir.path().join("sub");
    fs::create_dir(&subdir).expect("mkdir sub");
    let dotdot_alias = subdir.join("..").join("unit.fab");
    assert!(matches!(
        export_dual_document_to_path(
            &source_path,
            &dotdot_alias,
            &session,
            &req,
            valid_candidate,
            DualExportOptions::out_of_place_default(),
        ),
        Err(DualExportRefusal::OutputPathMatchesSource { .. })
    ));
    #[cfg(unix)]
    {
        let sym_alias = dir.path().join("sym.fab");
        std::os::unix::fs::symlink(&source_path, &sym_alias).expect("symlink");
        assert!(matches!(
            export_dual_document_to_path(
                &source_path,
                &sym_alias,
                &session,
                &req,
                valid_candidate,
                DualExportOptions::out_of_place_default(),
            ),
            Err(DualExportRefusal::OutputPathMatchesSource { .. })
        ));
        let hard_alias = dir.path().join("hard.fab");
        fs::hard_link(&source_path, &hard_alias).expect("hard_link");
        assert!(matches!(
            export_dual_document_to_path(
                &source_path,
                &hard_alias,
                &session,
                &req,
                valid_candidate,
                DualExportOptions::out_of_place_default(),
            ),
            Err(DualExportRefusal::OutputPathMatchesSource { .. })
        ));
    }

    // No output file and no staging .tmp-* file was created; source file is untouched.
    assert!(!out_path.exists());
    let entries = list_dir_entries(dir.path());
    assert!(
        !entries.iter().any(|name| name.contains(".tmp-")),
        "unexpected staging files left behind: {entries:?}"
    );
    assert_eq!(
        fs::read_to_string(&source_path).expect("read source"),
        authored
    );
}

#[test]
fn strip_dual_document_to_path_refuses_aliased_output_path() {
    let dir = TempDir::new().expect("tempdir");
    let dual_path = dir.path().join("unit.dual.fab");
    fs::write(&dual_path, "main {}\n").expect("write");
    assert!(matches!(
        strip_dual_document_to_path(&dual_path, &dual_path, None),
        Err(DualExportRefusal::OutputPathMatchesSource { .. })
    ));
}
