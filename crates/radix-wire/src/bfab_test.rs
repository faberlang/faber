use radix_sexp::bfab::{BfabLimits, SexpSectionSpec, decode_sexp_item_at, encode_sexp_container};
use radix_sexp::sexp;

use super::{
    BfabVerifyError, FORMAT2_REV0_TOC_VERSION, ITEM_INDEX_FIRST_SECTION, ITEM_INDEX_FORMAT_HEADER,
    ITEM_INDEX_REQUIRES, ITEM_INDEX_TIER, VerifiedBfabHeader, decode_verified_section,
    pack_tier_version, unpack_tier_version, verify_section_header,
};
use crate::envelope::{EnvelopeError, Format2Header};
use crate::features::FeatureListError;

#[test]
fn packed_toc_tier_version_round_trips() {
    assert_eq!(FORMAT2_REV0_TOC_VERSION, 131_072);
    assert_eq!(FORMAT2_REV0_TOC_VERSION, 0x0002_0000);
    assert_eq!(pack_tier_version(2, 0), 0x0002_0000);
    assert_eq!(unpack_tier_version(131_072), (2, 0));
    assert_eq!(unpack_tier_version(169), (0, 169));
    assert_eq!(pack_tier_version(0, 169), 169);
    assert_eq!(
        unpack_tier_version(pack_tier_version(u16::MAX, u16::MAX)),
        (u16::MAX, u16::MAX)
    );
}

#[test]
fn item_index_seek_and_pre_body_verification_succeeds() {
    let doc = sexp::parse(
        r#"
(
  hir
  (format 2 0)
  (requires (rational-v1))
  (interner)
  (module)
  (source (path "rational.fab"))
  (type-table)
)
"#,
    )
    .unwrap();
    let bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: FORMAT2_REV0_TOC_VERSION,
        include_item_index: true,
        root: &doc,
    }])
    .expect("encode BFAB Format-2 container");

    // Verify exact item_index positions documented in docs/design/ir-format-2-spec.md §5.2.
    assert_eq!(
        decode_sexp_item_at(&bytes, "hir", ITEM_INDEX_TIER, &BfabLimits::default()).unwrap(),
        Some(sexp::parse("hir").unwrap())
    );
    assert_eq!(
        decode_sexp_item_at(
            &bytes,
            "hir",
            ITEM_INDEX_FORMAT_HEADER,
            &BfabLimits::default()
        )
        .unwrap(),
        Some(sexp::parse("(format 2 0)").unwrap())
    );
    assert_eq!(
        decode_sexp_item_at(&bytes, "hir", ITEM_INDEX_REQUIRES, &BfabLimits::default()).unwrap(),
        Some(sexp::parse("(requires (rational-v1))").unwrap())
    );
    assert_eq!(
        decode_sexp_item_at(
            &bytes,
            "hir",
            ITEM_INDEX_FIRST_SECTION,
            &BfabLimits::default()
        )
        .unwrap(),
        Some(sexp::parse("(interner)").unwrap())
    );

    let verified = verify_section_header(
        &bytes,
        "hir",
        "hir",
        2,
        0,
        &["rational-v1"],
        &BfabLimits::default(),
    )
    .expect("verified header");
    assert_eq!(
        verified,
        VerifiedBfabHeader {
            section: "hir".to_owned(),
            tier: "hir".to_owned(),
            format: 2,
            revision: 0,
            toc_version: FORMAT2_REV0_TOC_VERSION,
            requires: vec!["rational-v1".to_owned()],
        }
    );

    let (hdr, section) = decode_verified_section(
        &bytes,
        "hir",
        "hir",
        2,
        0,
        &["rational-v1"],
        &BfabLimits::default(),
    )
    .expect("full verified decode");
    assert_eq!(
        hdr,
        Format2Header {
            tier: "hir".to_owned(),
            format: 2,
            revision: 0,
            requires: vec!["rational-v1".to_owned()],
        }
    );
    assert_eq!(section.root, doc);
}

#[test]
fn bfab_verifier_rejects_toc_mismatch_unsupported_version_and_requires() {
    // 1. TOC version vs section header `(format F R)` mismatch: TOC says [2, 0], header says [2, 1].
    let mismatched_doc = sexp::parse("(hir (format 2 1) (requires ()) (interner))").unwrap();
    let mismatched_bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: FORMAT2_REV0_TOC_VERSION,
        include_item_index: true,
        root: &mismatched_doc,
    }])
    .unwrap();
    let empty: [&str; 0] = [];
    assert_eq!(
        verify_section_header(
            &mismatched_bytes,
            "hir",
            "hir",
            2,
            0,
            &empty,
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::TocHeaderMismatch {
            toc_format: 2,
            toc_revision: 0,
            header_format: 2,
            header_revision: 1,
        })
    );

    // 2. Unsupported TOC version (legacy 169 or format 3 0) rejected at TOC scan time.
    let legacy_bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: 169,
        include_item_index: false,
        root: &sexp::parse("(artifact (header 169 0))").unwrap(),
    }])
    .unwrap();
    assert_eq!(
        verify_section_header(
            &legacy_bytes,
            "hir",
            "hir",
            2,
            0,
            &empty,
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::UnsupportedTocVersion {
            found_format: 0,
            found_revision: 169,
            expected_format: 2,
            expected_revision: 0,
        })
    );

    // 3. Unsupported feature in `requires` at item_index[5] rejected pre-body.
    let future_doc = sexp::parse(
        "(hir (format 2 0) (requires (future-feature-v1)) (interner) (module) (source) (type-table))",
    )
    .unwrap();
    let future_bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: FORMAT2_REV0_TOC_VERSION,
        include_item_index: true,
        root: &future_doc,
    }])
    .unwrap();
    assert_eq!(
        verify_section_header(
            &future_bytes,
            "hir",
            "hir",
            2,
            0,
            &["rational-v1"],
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::UnsupportedFeatures {
            missing: vec!["future-feature-v1".to_owned()],
        })
    );

    // 4. Unsorted `requires` at item_index[5] rejected pre-body.
    let unsorted_req_doc =
        sexp::parse("(hir (format 2 0) (requires (targeted-break-v1 rational-v1)) (interner))")
            .unwrap();
    let unsorted_req_bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: FORMAT2_REV0_TOC_VERSION,
        include_item_index: true,
        root: &unsorted_req_doc,
    }])
    .unwrap();
    assert_eq!(
        verify_section_header(
            &unsorted_req_bytes,
            "hir",
            "hir",
            2,
            0,
            &["rational-v1", "targeted-break-v1"],
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::Envelope(EnvelopeError::RequiresList(
            FeatureListError::UnsortedTag {
                previous: "targeted-break-v1".to_owned(),
                tag: "rational-v1".to_owned(),
            }
        )))
    );

    // 5. Missing section returns MissingSection.
    assert_eq!(
        verify_section_header(
            &future_bytes,
            "mir",
            "mir",
            2,
            0,
            &empty,
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::MissingSection {
            section: "mir".to_owned()
        })
    );
}

#[test]
fn bfab_verifier_rejects_missing_index_wrong_tier_and_tampered_digest() {
    let valid_doc = sexp::parse("(hir (format 2 0) (requires ()) (interner))").unwrap();
    let no_index = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: FORMAT2_REV0_TOC_VERSION,
        include_item_index: false,
        root: &valid_doc,
    }])
    .unwrap();
    let empty: [&str; 0] = [];
    assert!(matches!(
        verify_section_header(
            &no_index,
            "hir",
            "hir",
            2,
            0,
            &empty,
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::Bfab(err)) if err.kind == radix_sexp::bfab::BfabErrorKind::InvalidItemIndex
    ));

    let wrong_tier_doc = sexp::parse("(mir (format 2 0) (requires ()) (program))").unwrap();
    let wrong_tier_bytes = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: FORMAT2_REV0_TOC_VERSION,
        include_item_index: true,
        root: &wrong_tier_doc,
    }])
    .unwrap();
    assert_eq!(
        verify_section_header(
            &wrong_tier_bytes,
            "hir",
            "hir",
            2,
            0,
            &empty,
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::TierMismatch {
            expected: "hir".to_owned(),
            found: "mir".to_owned(),
        })
    );

    let mut tampered = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: FORMAT2_REV0_TOC_VERSION,
        include_item_index: true,
        root: &valid_doc,
    }])
    .unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xFF;
    assert!(matches!(
        verify_section_header(
            &tampered,
            "hir",
            "hir",
            2,
            0,
            &empty,
            &BfabLimits::default(),
        ),
        Err(BfabVerifyError::Bfab(err)) if err.kind == radix_sexp::bfab::BfabErrorKind::ChecksumMismatch
    ));
}
