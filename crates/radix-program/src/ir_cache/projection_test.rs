//! Byte-exact fixtures and refusal tests for reversible cached-IR source projections.

use std::collections::BTreeMap;

use radix_module::driver::split_frontmatter;

use super::{
    ArtifactTier, BareMarkerPolicy, CachedIrSectionSpec, CachedSectionDigest, DualExportBoundary,
    FreshnessStampCheck, LineEndingStyle, OriginalBytesRetention, PROJECTION_SCHEMA_VERSION,
    PayloadDigestCheck, ProjectionEditKind, ProjectionIntegritySurface, ProjectionOutputMode,
    ProjectionRefusalReason, SIGNATURE_SECTION_RANK, Sha256Hex, SignatureTrailerCheck,
    SignedInputPolicy, SourceProjectionPlan, inspect_integrity_surfaces, inspect_signature_trailer,
    merge_cached_sections, public_sexp_tier_name, snapshot_original_document,
    strip_cached_sections,
};

fn stamp(hex_byte: u8) -> Sha256Hex {
    Sha256Hex::parse("test.stamp", format!("{hex_byte:02x}").repeat(32)).expect("valid sha256")
}

fn append_v1_signature(unsigned: &str, eol: &str, digest_hex: &str) -> String {
    let payload = format!(
        "version = 1{eol}key = \"test-key\"{eol}role = \"publisher\"{eol}created = \"2026-12-19T17:00:00Z\"{eol}signature = \"AAAA\"{eol}"
    );
    format!("{unsigned}{eol}+++ signature ed25519 sha256:{digest_hex}{eol}{payload}")
}

fn dual_hir_spec(stamp_byte: u8, payload: &str) -> CachedIrSectionSpec {
    CachedIrSectionSpec::new(
        ArtifactTier::Hir,
        CachedSectionDigest::DualFreshness {
            stamp: stamp(stamp_byte),
        },
        payload.to_owned(),
    )
}

fn ir_only_hir_spec(payload: &str) -> CachedIrSectionSpec {
    let mut written = payload.to_owned();
    if !written.ends_with('\n') {
        written.push('\n');
    }
    CachedIrSectionSpec::new(
        ArtifactTier::Hir,
        CachedSectionDigest::IrOnlyPayload {
            digest: Sha256Hex::of_bytes(written.as_bytes()),
        },
        payload.to_owned(),
    )
}

#[test]
fn raw_source_lf_crlf_trailing_blank_and_missing_final_newline_round_trip_verbatim() {
    let cases = [
        (
            "lf_single",
            b"main {}\n".as_slice(),
            LineEndingStyle::Lf,
            true,
            "(hir (fn main))\n",
        ),
        (
            "lf_blank",
            b"main {}\n\n".as_slice(),
            LineEndingStyle::Lf,
            true,
            "(hir (fn main))\n",
        ),
        (
            "no_final_nl",
            b"main {}".as_slice(),
            LineEndingStyle::None,
            false,
            "(hir (fn main))\n",
        ),
        (
            "crlf_single",
            b"main {}\r\n".as_slice(),
            LineEndingStyle::Crlf,
            true,
            "(hir (fn main))\r\n",
        ),
        (
            "crlf_blank",
            b"main {}\r\n\r\n".as_slice(),
            LineEndingStyle::Crlf,
            true,
            "(hir (fn main))\r\n",
        ),
        (
            "crlf_no_final_nl",
            b"main {\r\n    print 1\r\n}".as_slice(),
            LineEndingStyle::Crlf,
            false,
            "(hir (fn main))\r\n",
        ),
        (
            "mixed_eols",
            b"main {\r\n    print 1\n}\n".as_slice(),
            LineEndingStyle::Mixed,
            true,
            "(hir (fn main))\n",
        ),
    ];

    let plan = SourceProjectionPlan::dual_out_of_place();
    for (label, original, expected_eol, expected_trailing_nl, payload) in cases {
        let out = merge_cached_sections(original, &[dual_hir_spec(0xaa, payload)], &plan)
            .unwrap_or_else(|err| panic!("{label}: merge failed: {err}"));

        assert_eq!(
            out.projected_surface,
            ProjectionIntegritySurface::DualFreshnessStamp
        );
        assert!(!out.stripped_signatures_from_copy);
        assert_eq!(out.reversal.original.line_endings, expected_eol, "{label}");
        assert_eq!(
            out.reversal.original.has_trailing_newline, expected_trailing_nl,
            "{label}"
        );

        // Merged document must always parse cleanly with Faber's frontmatter splitter.
        let merged_str = std::str::from_utf8(&out.merged_bytes).expect("utf8 merged");
        let split = split_frontmatter(merged_str)
            .unwrap_or_else(|err| panic!("{label}: split failed: {err}"));
        assert!(split.has_program, "{label}");
        assert_eq!(
            split.hir_section().expect("hir section").content,
            payload,
            "{label}"
        );

        // Metadata-free stripping fails closed because blank-line separators are ambiguous.
        let no_meta = strip_cached_sections(&out.merged_bytes, None)
            .expect_err("must refuse without metadata");
        assert!(
            matches!(
                no_meta,
                ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. }
            ),
            "{label}: {no_meta:?}"
        );

        // Metadata-assisted stripping restores the exact authored bytes.
        let restored = strip_cached_sections(&out.merged_bytes, Some(&out.reversal))
            .unwrap_or_else(|err| panic!("{label}: strip failed: {err}"));
        assert_eq!(restored.as_slice(), original, "{label}");

        // Reversal metadata survives canonical JSON round-trip.
        let encoded = serde_json::to_string(&out.reversal).expect("serialize reversal");
        let decoded: super::ReversalMetadata =
            serde_json::from_str(&encoded).expect("deserialize reversal");
        assert_eq!(
            strip_cached_sections(&out.merged_bytes, Some(&decoded)).expect("strip decoded"),
            original
        );
    }

    // Explicitly demonstrate the separator collision that motivates ReversalMetadata:
    // "main {}" and "main {}\n" yield the exact same merged bytes under blank-line framing.
    let no_nl =
        merge_cached_sections(b"main {}", &[dual_hir_spec(0x11, "(hir)\n")], &plan).expect("no nl");
    let with_nl = merge_cached_sections(b"main {}\n", &[dual_hir_spec(0x11, "(hir)\n")], &plan)
        .expect("with nl");
    assert_eq!(no_nl.merged_bytes, with_nl.merged_bytes);
    assert!(matches!(
        no_nl.reversal.edits[0].kind,
        ProjectionEditKind::InsertedSectionsWithAddedNewline { .. }
    ));
    assert!(matches!(
        with_nl.reversal.edits[0].kind,
        ProjectionEditKind::InsertedSections { .. }
    ));
    assert_eq!(
        strip_cached_sections(&no_nl.merged_bytes, Some(&no_nl.reversal)).expect("no nl"),
        b"main {}"
    );
    assert_eq!(
        strip_cached_sections(&with_nl.merged_bytes, Some(&with_nl.reversal)).expect("with nl"),
        b"main {}\n"
    );
}

#[test]
fn already_sectioned_and_legacy_bare_sources_preserve_unrelated_sections_byte_for_byte() {
    let sectioned = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "main {\n",
        "    print \"hi\"\n",
        "}\n",
        "\n",
        "+++ text stdout\n",
        "hi\n",
    );
    let plan = SourceProjectionPlan::dual_out_of_place();
    let out = merge_cached_sections(
        sectioned.as_bytes(),
        &[dual_hir_spec(0x22, "(hir)\n")],
        &plan,
    )
    .expect("merge into sectioned");
    let merged_str = std::str::from_utf8(&out.merged_bytes).expect("utf8");
    let split = split_frontmatter(merged_str).expect("split merged");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert_eq!(split.body, "main {\n    print \"hi\"\n}\n");
    assert_eq!(split.stream_sections().len(), 1);
    assert_eq!(split.stream_sections()[0].content, "hi\n");
    assert_eq!(out.reversal.original.non_ir_sections.len(), 1);
    assert_eq!(out.reversal.original.non_ir_sections[0].format, "text");
    assert_eq!(out.reversal.original.non_ir_sections[0].name, "stdout");
    assert!(merged_str.starts_with(sectioned));
    assert_eq!(
        strip_cached_sections(&out.merged_bytes, Some(&out.reversal)).expect("strip sectioned"),
        sectioned.as_bytes()
    );

    // Shebang + legacy bare +++ header pair preserved verbatim by default.
    let legacy = "#!/usr/bin/env fsh\n+++\nlocale = \"en\"\n+++\nmain {}\n";
    let legacy_out =
        merge_cached_sections(legacy.as_bytes(), &[dual_hir_spec(0x33, "(hir)\n")], &plan)
            .expect("merge into legacy bare header");
    assert!(legacy_out.reversal.original.has_shebang);
    assert!(legacy_out.reversal.original.has_legacy_bare_header);
    assert!(
        std::str::from_utf8(&legacy_out.merged_bytes)
            .expect("utf8")
            .starts_with(legacy)
    );
    assert_eq!(
        strip_cached_sections(&legacy_out.merged_bytes, Some(&legacy_out.reversal))
            .expect("strip legacy"),
        legacy.as_bytes()
    );

    // Rewriting legacy bare +++ without FullOriginal retention is refused.
    let mut rewrite_plan = SourceProjectionPlan::dual_out_of_place();
    rewrite_plan.bare_marker_policy = BareMarkerPolicy::RewriteToLabelled;
    let err = merge_cached_sections(
        legacy.as_bytes(),
        &[dual_hir_spec(0x33, "(hir)\n")],
        &rewrite_plan,
    )
    .expect_err("must refuse bare rewrite without FullOriginal");
    assert!(matches!(
        err,
        ProjectionRefusalReason::UnrecoverableBareMarkerRewrite { .. }
    ));
    assert_eq!(
        strip_cached_sections(
            &merge_cached_sections(
                legacy.as_bytes(),
                &[dual_hir_spec(0x33, "(hir)\n")],
                &SourceProjectionPlan {
                    retention: OriginalBytesRetention::FullOriginal,
                    ..rewrite_plan
                },
            )
            .expect("rewrite allowed with FullOriginal")
            .merged_bytes,
            None
        )
        .expect_err("still needs metadata"),
        ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
            detail: "cannot strip `+++ sexp` sections verbatim without reversal metadata (separator newline and prior-section state are ambiguous)".to_owned()
        }
    );
}

#[test]
fn canonical_multi_section_insertion_before_existing_mir_round_trips() {
    let original_with_blank = "+++ faber\nmain {}\n\n+++ sexp mir\n(mir)\n";
    let original_no_blank = "+++ faber\nmain {}\n+++ sexp mir\n(mir)\n";
    let specs = [
        CachedIrSectionSpec::new(
            ArtifactTier::Kir,
            CachedSectionDigest::DualFreshness { stamp: stamp(0x44) },
            "(kir)\n".to_owned(),
        ),
        dual_hir_spec(0x11, "(hir)\n"),
        CachedIrSectionSpec::new(
            ArtifactTier::Air,
            CachedSectionDigest::DualFreshness { stamp: stamp(0x22) },
            "(air)\n".to_owned(),
        ),
    ];
    let plan = SourceProjectionPlan::dual_out_of_place();

    for original in [original_with_blank, original_no_blank] {
        let out = merge_cached_sections(original.as_bytes(), &specs, &plan).expect("multi merge");
        let merged = std::str::from_utf8(&out.merged_bytes).expect("utf8");
        let split = split_frontmatter(merged).expect("split merged");
        let order: Vec<_> = split
            .ir_sections()
            .into_iter()
            .map(|s| s.kind.name())
            .collect();
        assert_eq!(order, ["hir", "air", "mir", "kir"]);
        assert_eq!(split.body, "main {}\n");
        assert_eq!(
            strip_cached_sections(&out.merged_bytes, Some(&out.reversal)).expect("restore exact"),
            original.as_bytes()
        );
    }
}

#[test]
fn existing_ir_section_replacement_requires_retaining_replaced_bytes() {
    let old_stamp = stamp(0x01);
    let original = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {{}}\n\n+++ sexp hir sha256:{old_stamp}\n(hir-old)\n\n+++ text stdout\nkeep me\n"
    );
    let new_spec = dual_hir_spec(0x02, "(hir-new-longer)\n");

    // Disabled by default.
    let refused_default = merge_cached_sections(
        original.as_bytes(),
        std::slice::from_ref(&new_spec),
        &SourceProjectionPlan::dual_out_of_place(),
    )
    .expect_err("replacement disabled by default");
    assert_eq!(
        refused_default,
        ProjectionRefusalReason::ExistingSectionReplacementRefused {
            tier: ArtifactTier::Hir
        }
    );

    // Enabled, but BoundaryOnly does NOT retain replaced section bytes -> refused!
    let boundary_only = SourceProjectionPlan {
        allow_replace_existing: true,
        retention: OriginalBytesRetention::BoundaryOnly,
        ..SourceProjectionPlan::dual_out_of_place()
    };
    let refused_retention = merge_cached_sections(
        original.as_bytes(),
        std::slice::from_ref(&new_spec),
        &boundary_only,
    )
    .expect_err("BoundaryOnly cannot reverse replacement");
    assert!(matches!(
        refused_retention,
        ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. }
    ));

    // ReplacedAndBoundary retains the exact replaced section bytes and restores verbatim.
    let retained_plan = SourceProjectionPlan {
        allow_replace_existing: true,
        retention: OriginalBytesRetention::ReplacedAndBoundary,
        ..SourceProjectionPlan::dual_out_of_place()
    };
    let out = merge_cached_sections(original.as_bytes(), &[new_spec], &retained_plan)
        .expect("replace with retained bytes");
    let merged_str = std::str::from_utf8(&out.merged_bytes).expect("utf8");
    let split = split_frontmatter(merged_str).expect("split replaced");
    assert_eq!(
        split.hir_section().expect("hir").content,
        "(hir-new-longer)\n"
    );
    assert_eq!(split.stream_sections()[0].content, "keep me\n");
    assert!(matches!(
        out.reversal.edits[0].kind,
        ProjectionEditKind::ReplacedSection {
            tier: ArtifactTier::Hir
        }
    ));
    assert_eq!(
        strip_cached_sections(&out.merged_bytes, Some(&out.reversal)).expect("restore replaced"),
        original.as_bytes()
    );

    // Replacing an EOF section that lacked a final newline also restores verbatim.
    let eof_no_nl = "main {}\n\n+++ sexp hir\n(old-no-nl)";
    let eof_out = merge_cached_sections(
        eof_no_nl.as_bytes(),
        &[dual_hir_spec(0x03, "(new)\n")],
        &retained_plan,
    )
    .expect("replace EOF no-nl");
    assert_eq!(
        strip_cached_sections(&eof_out.merged_bytes, Some(&eof_out.reversal))
            .expect("restore eof no-nl"),
        eof_no_nl.as_bytes()
    );

    // Tampering with retained edit bytes causes strip to fail closed.
    let mut broken = out.reversal.clone();
    broken.edits[0].original_bytes.clear();
    assert!(matches!(
        strip_cached_sections(&out.merged_bytes, Some(&broken)),
        Err(ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. })
    ));
}

#[test]
fn marker_like_text_inside_strings_and_comments_is_never_mis_split() {
    let source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "main {\n",
        "    # +++ sexp hir\n",
        "    # +++ signature ed25519 sha256:0000000000000000000000000000000000000000000000000000000000000000\n",
        "    let string a ← \"+++ sexp mir\"\n",
        "    let string b ← «outer «\n",
        "+++ sexp hir\n",
        "+++\n",
        "+++ signature ed25519 sha256:0000000000000000000000000000000000000000000000000000000000000000\n",
        "» still inside»\n",
        "    let string c ← `\n",
        "+++ sexp kir\n",
        "+++ signature ed25519 sha256:0000000000000000000000000000000000000000000000000000000000000000\n",
        "`\n",
        "    print a\n",
        "}\n",
    );

    assert!(inspect_signature_trailer(source).expect("scan").is_none());
    let out = merge_cached_sections(
        source.as_bytes(),
        &[dual_hir_spec(0x55, "(hir)\n")],
        &SourceProjectionPlan::dual_out_of_place(),
    )
    .expect("merge with marker-like literals");
    let merged_str = std::str::from_utf8(&out.merged_bytes).expect("utf8");
    let split = split_frontmatter(merged_str).expect("split merged");
    assert_eq!(split.ir_sections().len(), 1);
    assert!(split.body.contains("+++ sexp hir\n+++\n"));
    assert!(split.body.contains("+++ sexp kir\n"));
    assert_eq!(
        strip_cached_sections(&out.merged_bytes, Some(&out.reversal)).expect("restore exact"),
        source.as_bytes()
    );
}

#[test]
fn signed_input_matches_v1_byte_vectors_refuses_by_default_and_never_carries_old_signature() {
    // Vectors from docs/design/document-signing-v1.md §1.4.
    let vectors = [
        (
            "main {}",
            "\n",
            "153f967d08b5de278ada701541b5c56d0ab9731b9353433367587a48345b0652",
        ),
        (
            "main {}\n",
            "\n",
            "a75839bee76cc0df4a453a5c9347dfc6708b61116032afc27266a6ad9759d6c1",
        ),
        (
            "main {}\n\n",
            "\n",
            "886f519f7777d29c3816456b61e492a26722e29eb17d7bf6911af59e9c596ac4",
        ),
        (
            "main {}\r\n",
            "\r\n",
            "b9a1d8703c374bc5b6b89370b82caab2623adc46c47c97b4551918dec44f0362",
        ),
        (
            "main {}\r\n\r\n",
            "\r\n",
            "bef92e05a32eff9f035f4231510387621c5dce5a25c5580abcb02f91d3457715",
        ),
        (
            "#!/usr/bin/env faber\nmain {}",
            "\n",
            "c247a5e0daae0264c2b2a435a2b16cf0d7f7a77e050713139c1576011d7911a6",
        ),
        (
            "+++\nlocale = \"en\"\n+++\nmain {}\n",
            "\n",
            "31512d951d7a06f8326125a6d23f45e4744c35342cc8f8219210e919a8db37c3",
        ),
        (
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
            "\n",
            "429d11a1bbcf06923cde1e5186467c4da161898a5e65cf6429aa59bd02243cff",
        ),
        (
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let string s ← «\n+++ signature ed25519 sha256:0000000000000000000000000000000000000000000000000000000000000000\n»\n}\n",
            "\n",
            "a0f4e6891b4c5e161ad514cce10c51d3a55004a8cb3891cbd5ded146f949ffa9",
        ),
    ];

    for (unsigned, eol, expected_hex) in vectors {
        let signed = append_v1_signature(unsigned, eol, expected_hex);
        let trailer = inspect_signature_trailer(&signed)
            .expect("valid trailer")
            .expect("trailer present");
        assert_eq!(trailer.separator_eol_len, eol.len());
        assert_eq!(trailer.unsigned_prefix_sha256.as_str(), expected_hex);
        assert_eq!(
            &signed[trailer.unsigned_prefix_range.start..trailer.unsigned_prefix_range.end],
            unsigned
        );

        // Refused by default; never mutated.
        let refused = merge_cached_sections(
            signed.as_bytes(),
            &[dual_hir_spec(0x77, "(hir)\n")],
            &SourceProjectionPlan::dual_out_of_place(),
        )
        .expect_err("signed input must be refused by default");
        assert!(matches!(
            refused,
            ProjectionRefusalReason::SignedInputRefused {
                signature_count: 1,
                ..
            }
        ));

        // strip_cached_sections without metadata also refuses signed input.
        assert!(matches!(
            strip_cached_sections(signed.as_bytes(), None),
            Err(ProjectionRefusalReason::SignedInputRefused { .. })
        ));
    }

    // Carrying an old signature onto changed bytes is unconditionally forbidden.
    let signed = append_v1_signature(
        "main {}\n",
        "\n",
        "a75839bee76cc0df4a453a5c9347dfc6708b61116032afc27266a6ad9759d6c1",
    );
    let mut carryover_spec = dual_hir_spec(0x88, "(hir)\n");
    carryover_spec.carry_existing_signature = true;
    assert_eq!(
        merge_cached_sections(
            signed.as_bytes(),
            &[carryover_spec],
            &SourceProjectionPlan {
                signed_input_policy: SignedInputPolicy::AllowUnsignedOutOfPlaceCopy,
                ..SourceProjectionPlan::dual_out_of_place()
            },
        ),
        Err(ProjectionRefusalReason::SignatureCarryoverForbidden)
    );

    // Explicit unsigned out-of-place copy drops the signature trailer and never re-attaches it,
    // while retaining the removed trailer bytes so exact reversal restores the signed original.
    let unsigned_copy_plan = SourceProjectionPlan {
        signed_input_policy: SignedInputPolicy::AllowUnsignedOutOfPlaceCopy,
        retention: OriginalBytesRetention::ReplacedAndBoundary,
        ..SourceProjectionPlan::dual_out_of_place()
    };
    let copy_out = merge_cached_sections(
        signed.as_bytes(),
        &[dual_hir_spec(0x88, "(hir)\n")],
        &unsigned_copy_plan,
    )
    .expect("unsigned out-of-place copy");
    assert!(copy_out.stripped_signatures_from_copy);
    let copy_str = std::str::from_utf8(&copy_out.merged_bytes).expect("utf8");
    assert!(inspect_signature_trailer(copy_str).expect("scan").is_none());
    assert!(!copy_str.contains("+++ signature"));
    assert_eq!(
        strip_cached_sections(&copy_out.merged_bytes, Some(&copy_out.reversal))
            .expect("restore exact signed"),
        signed.as_bytes()
    );

    // BoundaryOnly cannot reverse stripping a signature trailer.
    assert!(matches!(
        merge_cached_sections(
            signed.as_bytes(),
            &[dual_hir_spec(0x88, "(hir)\n")],
            &SourceProjectionPlan {
                signed_input_policy: SignedInputPolicy::AllowUnsignedOutOfPlaceCopy,
                retention: OriginalBytesRetention::BoundaryOnly,
                ..SourceProjectionPlan::dual_out_of_place()
            },
        ),
        Err(ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. })
    ));

    // Malformed, byte-zero, empty, and non-terminal signatures are all refused.
    assert_eq!(SIGNATURE_SECTION_RANK, 15);
    let hex0 = "0".repeat(64);
    for bad in [
        format!("+++ signature ed25519 sha256:{hex0}\nversion = 1\n"),
        format!("main {{}}\n\n+++ signature ed25519 sha256:{hex0}\n   \n"),
        format!(
            "main {{}}\n\n+++ signature ed25519 sha256:{hex0}\nversion = 1\n\n+++ text stdout\nhi\n"
        ),
        "main {}\n\n+++ signature ed25519 sha256:bad\nversion = 1\n".to_owned(),
        format!("main {{}}\n\n+++ signature ED25519 sha256:{hex0}\nversion = 1\n"),
        format!("main {{}}\n\n+++ signature ed25519 sha256:{hex0} \nversion = 1\n"),
    ] {
        assert!(
            matches!(
                inspect_signature_trailer(&bad),
                Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming { .. })
            ),
            "expected refusal for {bad:?}"
        );
    }
}

#[test]
fn iface_internal_tier_is_explicitly_refused_for_public_export() {
    assert_eq!(
        public_sexp_tier_name(ArtifactTier::Iface),
        Err(ProjectionRefusalReason::InternalTierNotPublic {
            tier: ArtifactTier::Iface
        })
    );
    let iface_spec = CachedIrSectionSpec::new(
        ArtifactTier::Iface,
        CachedSectionDigest::Unstamped,
        "(iface)\n".to_owned(),
    );
    assert_eq!(
        merge_cached_sections(
            b"main {}\n",
            &[iface_spec],
            &SourceProjectionPlan::dual_out_of_place()
        ),
        Err(ProjectionRefusalReason::InternalTierNotPublic {
            tier: ArtifactTier::Iface
        })
    );
}

#[test]
fn dual_freshness_ir_only_payload_digest_and_signature_remain_strictly_independent() {
    let payload = "(hir (fn main))\n";
    let payload_digest = Sha256Hex::of_bytes(payload.as_bytes());
    let freshness_stamp = stamp(0xfe);
    assert_ne!(payload_digest, freshness_stamp);

    // 1. IR-only payload digest is rejected on dual documents.
    let err = merge_cached_sections(
        b"main {}\n",
        &[ir_only_hir_spec(payload)],
        &SourceProjectionPlan::dual_out_of_place(),
    )
    .expect_err("payload digest must not be accepted as dual freshness");
    assert_eq!(
        err,
        ProjectionRefusalReason::IntegritySurfaceMismatch {
            tier: ArtifactTier::Hir,
            expected: ProjectionIntegritySurface::DualFreshnessStamp,
            found: ProjectionIntegritySurface::IrOnlyPayloadDigest,
        }
    );

    // 2. Dual freshness stamp is rejected on IR-only documents.
    let ir_only_src = format!("+++ sexp hir sha256:{payload_digest}\n{payload}");
    let err = merge_cached_sections(
        ir_only_src.as_bytes(),
        &[dual_hir_spec(0xfe, "(hir (fn main))\n")],
        &SourceProjectionPlan {
            allow_replace_existing: true,
            ..SourceProjectionPlan::ir_only_out_of_place()
        },
    )
    .expect_err("dual freshness must not be accepted on IR-only doc");
    assert_eq!(
        err,
        ProjectionRefusalReason::IntegritySurfaceMismatch {
            tier: ArtifactTier::Hir,
            expected: ProjectionIntegritySurface::IrOnlyPayloadDigest,
            found: ProjectionIntegritySurface::DualFreshnessStamp,
        }
    );

    // 3. Mismatched IR-only payload digest is rejected.
    let bad_ir_spec = CachedIrSectionSpec::new(
        ArtifactTier::Hir,
        CachedSectionDigest::IrOnlyPayload {
            digest: stamp(0x99),
        },
        payload.to_owned(),
    );
    assert!(matches!(
        merge_cached_sections(
            ir_only_src.as_bytes(),
            &[bad_ir_spec],
            &SourceProjectionPlan {
                allow_replace_existing: true,
                ..SourceProjectionPlan::ir_only_out_of_place()
            },
        ),
        Err(ProjectionRefusalReason::PayloadDigestMismatch { .. })
    ));

    // 4. Separate reporting on IR-only document (payload checked; freshness absent).
    let ir_report =
        inspect_integrity_surfaces(ir_only_src.as_bytes(), &BTreeMap::new()).expect("ir report");
    assert_eq!(ir_report.boundary, DualExportBoundary::IrOnlyDocument);
    assert_eq!(
        ir_report.ir_payload_checks.get(&ArtifactTier::Hir),
        Some(&PayloadDigestCheck::Matches {
            digest: payload_digest.clone()
        })
    );
    assert!(ir_report.dual_freshness_checks.is_empty());
    assert_eq!(ir_report.signature_check, SignatureTrailerCheck::Unsigned);

    // 5. Separate reporting on signed dual document: valid freshness + mismatched signature,
    // and valid signature + mismatched freshness are completely independent.
    let dual_doc = format!("main {{}}\n\n+++ sexp hir sha256:{freshness_stamp}\n{payload}");
    let dual_sha = Sha256Hex::of_bytes(dual_doc.as_bytes());
    let wrong_sig = append_v1_signature(&dual_doc, "\n", &"0".repeat(64));
    let mut expected_fresh = BTreeMap::new();
    expected_fresh.insert(ArtifactTier::Hir, freshness_stamp.clone());

    let report_fresh_ok_sig_bad =
        inspect_integrity_surfaces(wrong_sig.as_bytes(), &expected_fresh).expect("report 1");
    assert_eq!(
        report_fresh_ok_sig_bad.boundary,
        DualExportBoundary::DualWithAuthoredSource
    );
    assert!(report_fresh_ok_sig_bad.ir_payload_checks.is_empty());
    assert_eq!(
        report_fresh_ok_sig_bad
            .dual_freshness_checks
            .get(&ArtifactTier::Hir),
        Some(&FreshnessStampCheck::Matches {
            stamp: freshness_stamp.clone()
        })
    );
    assert!(matches!(
        report_fresh_ok_sig_bad.signature_check,
        SignatureTrailerCheck::PrefixDigestMismatch { .. }
    ));

    let valid_sig = append_v1_signature(&dual_doc, "\n", dual_sha.as_str());
    let mut stale_fresh = BTreeMap::new();
    stale_fresh.insert(ArtifactTier::Hir, stamp(0x01));
    let report_fresh_bad_sig_ok =
        inspect_integrity_surfaces(valid_sig.as_bytes(), &stale_fresh).expect("report 2");
    assert_eq!(
        report_fresh_bad_sig_ok
            .dual_freshness_checks
            .get(&ArtifactTier::Hir),
        Some(&FreshnessStampCheck::Mismatch {
            declared: freshness_stamp,
            actual: stamp(0x01),
        })
    );
    assert_eq!(
        report_fresh_bad_sig_ok.signature_check,
        SignatureTrailerCheck::PrefixDigestMatches {
            unsigned_prefix_sha256: dual_sha,
            signature_count: 1,
        }
    );

    // 6. Unsupported signature digest algorithm reported distinctly.
    let alt_sig = format!(
        "{dual_doc}\n+++ signature pq-sig sha512:{}\nversion = 1\n",
        "ab".repeat(32)
    );
    let alt_report =
        inspect_integrity_surfaces(alt_sig.as_bytes(), &expected_fresh).expect("alt report");
    assert!(matches!(
        alt_report.signature_check,
        SignatureTrailerCheck::UnsupportedDigestAlgorithm { ref digest_alg, .. } if digest_alg == "sha512"
    ));

    // Cross-check against radix_module's authoritative digest functions when hir-fhir is enabled.
    #[cfg(feature = "hir-fhir")]
    {
        assert_eq!(
            radix_module::driver::portable_hir_payload_digest(payload),
            payload_digest.as_str()
        );
        let real_freshness = radix_module::driver::portable_hir_freshness_stamp("main {}\n", &[]);
        assert_ne!(real_freshness, payload_digest.as_str());
    }
}

#[test]
fn refusal_guards_cover_inplace_bom_utf8_duplicates_empty_boundary_and_tamper() {
    let plan = SourceProjectionPlan::dual_out_of_place();
    let hir = dual_hir_spec(0x10, "(hir)\n");

    // In-place mutation refused.
    assert!(matches!(
        merge_cached_sections(
            b"main {}\n",
            std::slice::from_ref(&hir),
            &SourceProjectionPlan {
                output_mode: ProjectionOutputMode::InPlace,
                ..plan.clone()
            }
        ),
        Err(ProjectionRefusalReason::InPlaceMutationRefused { .. })
    ));

    // BOM and invalid UTF-8 refused.
    assert_eq!(
        merge_cached_sections(
            "\u{FEFF}main {}\n".as_bytes(),
            std::slice::from_ref(&hir),
            &plan
        ),
        Err(ProjectionRefusalReason::ByteOrderMark)
    );
    assert!(matches!(
        merge_cached_sections(&[0xff, 0xfe], std::slice::from_ref(&hir), &plan),
        Err(ProjectionRefusalReason::InvalidUtf8 { valid_up_to: 0 })
    ));

    // Duplicate target section & empty payload refused.
    assert_eq!(
        merge_cached_sections(b"main {}\n", &[hir.clone(), hir.clone()], &plan),
        Err(ProjectionRefusalReason::DuplicateTargetSection {
            tier: ArtifactTier::Hir
        })
    );
    assert_eq!(
        merge_cached_sections(
            b"main {}\n",
            &[CachedIrSectionSpec::new(
                ArtifactTier::Hir,
                CachedSectionDigest::Unstamped,
                "   \n".to_owned()
            )],
            &plan
        ),
        Err(ProjectionRefusalReason::EmptySectionPayload {
            tier: ArtifactTier::Hir
        })
    );

    // Lone trailing CR refused.
    assert!(matches!(
        merge_cached_sections(b"main {}\r", std::slice::from_ref(&hir), &plan),
        Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming { .. })
    ));

    // Boundary mismatch refused.
    assert_eq!(
        merge_cached_sections(
            b"main {}\n",
            &[ir_only_hir_spec("(hir)\n")],
            &SourceProjectionPlan::ir_only_out_of_place()
        ),
        Err(ProjectionRefusalReason::BoundaryMismatch {
            expected: DualExportBoundary::IrOnlyDocument,
            found: DualExportBoundary::DualWithAuthoredSource,
        })
    );

    // OriginalBytesRetention::None refuses when require_exact_inverse = true,
    // and succeeds with irreversible metadata when require_exact_inverse = false.
    assert!(matches!(
        merge_cached_sections(
            b"main {}\n",
            std::slice::from_ref(&hir),
            &SourceProjectionPlan {
                retention: OriginalBytesRetention::None,
                require_exact_inverse: true,
                ..plan.clone()
            }
        ),
        Err(ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. })
    ));
    let irrev = merge_cached_sections(
        b"main {}\n",
        std::slice::from_ref(&hir),
        &SourceProjectionPlan {
            retention: OriginalBytesRetention::None,
            require_exact_inverse: false,
            ..plan.clone()
        },
    )
    .expect("irreversible allowed when opt-out");
    assert!(matches!(
        strip_cached_sections(&irrev.merged_bytes, Some(&irrev.reversal)),
        Err(ProjectionRefusalReason::InsufficientOriginBytesForExactInverse { .. })
    ));

    // Tampered merged document and unsupported schema version refused.
    let valid = merge_cached_sections(b"main {}\n", &[hir], &plan).expect("valid merge");
    let mut tampered = valid.merged_bytes.clone();
    tampered[0] = b'M';
    assert!(matches!(
        strip_cached_sections(&tampered, Some(&valid.reversal)),
        Err(ProjectionRefusalReason::MergedDocumentModified { .. })
    ));

    let mut wrong_schema = valid.reversal.clone();
    wrong_schema.schema_version = PROJECTION_SCHEMA_VERSION + 1;
    assert_eq!(
        strip_cached_sections(&valid.merged_bytes, Some(&wrong_schema)),
        Err(ProjectionRefusalReason::UnsupportedSchemaVersion {
            found: PROJECTION_SCHEMA_VERSION + 1,
            expected: PROJECTION_SCHEMA_VERSION,
        })
    );

    // FullOriginal snapshot retains exact raw bytes and verifies digest.
    let snap = snapshot_original_document(b"main {}\r\n", OriginalBytesRetention::FullOriginal)
        .expect("snapshot");
    assert_eq!(snap.raw_bytes.as_deref(), Some(b"main {}\r\n".as_slice()));
}
