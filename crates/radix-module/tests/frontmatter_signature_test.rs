//! Tests for terminal repeatable `+++ signature` trailer scanning (`docs/design/document-signing-v1.md`).

use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{
    FrontmatterError, SignatureSection, SourceLoadError, peel_raw_source, section_rank, source_load_diagnostic,
    splice_air_section, splice_hir_cache_section, splice_hir_section, splice_lean_model_section, splice_lir_section,
    split_frontmatter,
};

const ZERO_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const ALT_SHA256: &str = "429d11a1bbcf06923cde1e5186467c4da161898a5e65cf6429aa59bd02243cff";
const SAMPLE_PAYLOAD: &str = "version = 1\nkey = \"faberlang-release-2026-12\"\nrole = \"publisher\"\ncreated = \"2026-12-13T17:00:00Z\"\nsignature = \"AAAA\"\n";

fn signed_doc(unsigned: &str, eol: &str, digest_hex: &str, payload: &str) -> String {
    format!("{unsigned}{eol}+++ signature ed25519 sha256:{digest_hex}{eol}{payload}")
}

#[test]
fn worked_indexed_byte_examples_match_spec_vectors() {
    // Table from docs/design/document-signing-v1.md §1.4.
    let cases: &[(&str, &str, usize, &str)] = &[
        (
            "no_final_newline",
            "main {}",
            8,
            "153f967d08b5de278ada701541b5c56d0ab9731b9353433367587a48345b0652",
        ),
        (
            "single_lf",
            "main {}\n",
            9,
            "a75839bee76cc0df4a453a5c9347dfc6708b61116032afc27266a6ad9759d6c1",
        ),
        (
            "trailing_blank_lf",
            "main {}\n\n",
            10,
            "886f519f7777d29c3816456b61e492a26722e29eb17d7bf6911af59e9c596ac4",
        ),
        (
            "single_crlf",
            "main {}\r\n",
            11,
            "b9a1d8703c374bc5b6b89370b82caab2623adc46c47c97b4551918dec44f0362",
        ),
        (
            "trailing_blank_crlf",
            "main {}\r\n\r\n",
            13,
            "bef92e05a32eff9f035f4231510387621c5dce5a25c5580abcb02f91d3457715",
        ),
        (
            "shebang_no_final_nl",
            "#!/usr/bin/env faber\nmain {}",
            29,
            "c247a5e0daae0264c2b2a435a2b16cf0d7f7a77e050713139c1576011d7911a6",
        ),
        (
            "legacy_bare_header",
            "+++\nlocale = \"en\"\n+++\nmain {}\n",
            31,
            "31512d951d7a06f8326125a6d23f45e4744c35342cc8f8219210e919a8db37c3",
        ),
        (
            "standard_toml_and_faber",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
            43,
            "429d11a1bbcf06923cde1e5186467c4da161898a5e65cf6429aa59bd02243cff",
        ),
        (
            "marker_inside_guillemet",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let string s ← «\n+++ signature ed25519 sha256:0000000000000000000000000000000000000000000000000000000000000000\n»\n}\n",
            165,
            "a0f4e6891b4c5e161ad514cce10c51d3a55004a8cb3891cbd5ded146f949ffa9",
        ),
    ];

    for &(label, unsigned, expected_m0, expected_sha256) in cases {
        let eol = if unsigned.ends_with("\r\n") { "\r\n" } else { "\n" };
        assert_eq!(handroll::sha256_hex(unsigned.as_bytes()), expected_sha256, "{label} digest");
        let signed = signed_doc(unsigned, eol, expected_sha256, SAMPLE_PAYLOAD);
        assert_eq!(
            signed.find(&format!("{eol}+++ signature ed25519 sha256:{expected_sha256}")),
            Some(expected_m0 - eol.len()),
            "{label} m0"
        );

        let before = split_frontmatter(unsigned).unwrap();
        let after = split_frontmatter(&signed).unwrap();

        assert_eq!(after.shebang, before.shebang, "{label} shebang");
        assert_eq!(after.frontmatter_text, before.frontmatter_text, "{label} frontmatter_text");
        assert_eq!(after.body, before.body, "{label} body");
        assert_eq!(after.body_byte_offset, before.body_byte_offset, "{label} body_byte_offset");
        assert_eq!(after.has_program, before.has_program, "{label} has_program");
        assert_eq!(after.test, before.test, "{label} test");
        assert_eq!(after.warnings, before.warnings, "{label} warnings");

        let sigs = after.signature_sections();
        assert_eq!(sigs.len(), 1, "{label} sig count");
        assert_eq!(sigs[0].signing_alg, "ed25519", "{label}");
        assert_eq!(sigs[0].digest_alg, "sha256", "{label}");
        assert_eq!(sigs[0].digest, expected_sha256, "{label}");
        assert_eq!(sigs[0].content, SAMPLE_PAYLOAD, "{label}");

        let peeled = peel_raw_source("signed.fab", &signed).unwrap();
        assert_eq!(peeled.signature_sections(), sigs, "{label} peeled");
    }
}

#[test]
fn repeatable_multi_signature_and_future_algorithms_are_accepted() {
    let future_hex = "ab".repeat(64); // 128 lowercase hex chars for sha512
    let unsigned = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n";
    let sig1_payload =
        "version = 1\nkey = \"k1\"\nrole = \"publisher\"\ncreated = \"2026-12-13T17:00:00Z\"\nsignature = \"AAAA\"";
    let sig2_payload =
        "version = 1\nkey = \"k2\"\nrole = \"author\"\ncreated = \"2026-12-13T18:00:00Z\"\nsignature = \"BBBB\"\n";
    let sig3_payload =
        "version = 1\nkey = \"k3\"\nrole = \"reviewer\"\ncreated = \"2026-12-13T19:00:00Z\"\nsignature = \"CCCC\"\n";

    // sig1 lacks final newline -> subsequent-append inserts two LFs; scanner strips single blank line.
    let doc = format!(
        "{unsigned}\n+++ signature ed25519 sha256:{ALT_SHA256}\n{sig1_payload}\n\n+++ signature ml-dsa-65 sha512:{future_hex}\n{sig2_payload}\n+++ signature ed25519 sha256:{ALT_SHA256}\n{sig3_payload}"
    );
    let split = split_frontmatter(&doc).unwrap();
    assert_eq!(split.body, "main {}\n");
    let sigs = split.signature_sections();
    assert_eq!(sigs.len(), 3);
    assert_eq!(
        (sigs[0].signing_alg, sigs[0].digest_alg, sigs[0].digest),
        ("ed25519", "sha256", ALT_SHA256)
    );
    assert_eq!(
        (sigs[1].signing_alg, sigs[1].digest_alg, sigs[1].digest),
        ("ml-dsa-65", "sha512", future_hex.as_str())
    );
    assert_eq!(
        (sigs[2].signing_alg, sigs[2].digest_alg, sigs[2].digest),
        ("ed25519", "sha256", ALT_SHA256)
    );
    assert_eq!(sigs[0].content, format!("{sig1_payload}\n"));
    assert_eq!(sigs[1].content, sig2_payload);
    assert_eq!(sigs[2].content, sig3_payload);

    assert_eq!(section_rank(&format!("+++ signature ed25519 sha256:{ALT_SHA256}")), Some(15));
    assert_eq!(section_rank(&format!("+++ signature ml-dsa-65 sha512:{future_hex}")), Some(15));
    assert_eq!(
        SignatureSection::parse_marker(&format!("+++ signature ml-dsa-65 sha512:{future_hex}")),
        Some(("ml-dsa-65", "sha512", future_hex.as_str()))
    );
}

#[test]
fn marker_like_lines_inside_backtick_and_test_literals_are_ignored() {
    let source = format!(
        "+++ faber\nmain {{\n    let string s ← `\n+++ signature ed25519 sha256:{ZERO_SHA256}\n`\n}}\n\n+++ faber test\ntest \"literal\" {{\n    let string t ← «\n+++ signature ed25519 sha256:{ZERO_SHA256}\n»\n}}\n"
    );
    let digest = handroll::sha256_hex(source.as_bytes());
    let signed = signed_doc(&source, "\n", &digest, SAMPLE_PAYLOAD);
    let split = split_frontmatter(&signed).unwrap();
    assert_eq!(split.signature_sections().len(), 1);
    assert_eq!(split.signature_sections()[0].digest, digest);
    assert!(split.body.contains("+++ signature"));
    assert!(split.test.unwrap().content.contains("+++ signature"));
}

#[test]
fn terminal_only_rule_rejects_any_section_after_signature() {
    let trailing_sections = [
        ("+++", ""),
        ("+++ toml", "toml"),
        ("+++ faber", "faber"),
        ("+++ faber test", "faber test"),
        ("+++ license mit", "license mit"),
        ("+++ latex explain", "latex explain"),
        ("+++ text stdout", "text stdout"),
        ("+++ sexp hir", "sexp hir"),
        ("+++ lean proof", "lean proof"),
    ];
    for (marker, expected_section) in trailing_sections {
        let doc = format!(
            "+++ faber\nmain {{}}\n\n+++ signature ed25519 sha256:{ZERO_SHA256}\nversion = 1\n\n{marker}\npayload\n"
        );
        let err = split_frontmatter(&doc).unwrap_err();
        assert_eq!(
            err,
            FrontmatterError::SectionAfterSignature { line: 7, section: expected_section.to_owned() },
            "{marker}"
        );
        assert_eq!(err.issue(), "section_after_signature");
        assert_eq!(err.facts(), [("section", expected_section.to_owned())]);
        let diag = source_load_diagnostic("bad.fab", &SourceLoadError::Frontmatter("bad.fab".to_owned(), err));
        assert_eq!(diag.diagnostic_id, Some(DiagnosticId::SectionAfterSignature));
        assert_eq!(diag.line, Some(7));
    }

    // Unclosed backtick/guillemet inside signature payload must NOT hide a trailing marker.
    let sneaky = format!(
        "+++ faber\nmain {{}}\n\n+++ signature ed25519 sha256:{ZERO_SHA256}\nnote = \"`«\"\n+++ faber\nmain {{}}\n"
    );
    assert!(matches!(
        split_frontmatter(&sneaky),
        Err(FrontmatterError::SectionAfterSignature { line: 6, .. })
    ));
}

#[test]
fn signature_only_and_leading_signature_documents_are_rejected() {
    for doc in [
        format!("+++ signature ed25519 sha256:{ZERO_SHA256}\nversion = 1\n"),
        format!("#!/usr/bin/env faber\n+++ signature ed25519 sha256:{ZERO_SHA256}\nversion = 1\n"),
        format!("+++ toml\nlocale = \"en\"\n\n+++ signature ed25519 sha256:{ZERO_SHA256}\nversion = 1\n"),
        format!(
            "+++ signature ed25519 sha256:{ZERO_SHA256}\nversion = 1\n\n+++ signature ed25519 sha256:{ALT_SHA256}\nversion = 1\n"
        ),
        format!("  \n+++ signature ed25519 sha256:{ZERO_SHA256}\nversion = 1\n"),
    ] {
        assert_eq!(
            split_frontmatter(&doc).unwrap_err(),
            FrontmatterError::MissingProgram,
            "{doc:?}"
        );
    }

    let leading_with_faber =
        format!("+++ signature ed25519 sha256:{ZERO_SHA256}\nversion = 1\n\n+++ faber\nmain {{}}\n");
    assert!(matches!(
        split_frontmatter(&leading_with_faber),
        Err(FrontmatterError::SectionAfterSignature { line: 4, .. })
    ));
}

#[test]
fn empty_and_malformed_signature_sections_are_rejected() {
    for empty_doc in [
        format!("main {{}}\n\n+++ signature ed25519 sha256:{ZERO_SHA256}\n"),
        format!("main {{}}\n\n+++ signature ed25519 sha256:{ZERO_SHA256}\n   \n\t\n"),
        format!("+++ faber\nmain {{}}\n+++ signature ed25519 sha256:{ZERO_SHA256}\n"),
    ] {
        let err = split_frontmatter(&empty_doc).unwrap_err();
        assert_eq!(err.issue(), "empty_section", "{empty_doc:?}: {err:?}");
        let diag = source_load_diagnostic("empty.fab", &SourceLoadError::Frontmatter("empty.fab".to_owned(), err));
        assert_eq!(diag.diagnostic_id, Some(DiagnosticId::EmptyDocumentSection));
    }

    let upper_hex = "A".repeat(64);
    let odd_hex = "a".repeat(33);
    let short_hex = "a".repeat(30);
    let long_hex = "a".repeat(258);
    let bad_markers = [
        "+++ signature".to_owned(),
        "+++ signature ed25519".to_owned(),
        format!("+++ signature ed25519 sha256:{ZERO_SHA256} "),
        format!("+++ signature ed25519 sha256:{ZERO_SHA256} extra"),
        format!("+++ signature  ed25519 sha256:{ZERO_SHA256}"),
        format!("+++ signature ed25519  sha256:{ZERO_SHA256}"),
        format!("+++ signature\ted25519 sha256:{ZERO_SHA256}"),
        format!("+++ signature ed25519\tsha256:{ZERO_SHA256}"),
        format!("+++ signature ED25519 sha256:{ZERO_SHA256}"),
        format!("+++ signature ed25519 SHA256:{ZERO_SHA256}"),
        format!("+++ signature ed25519 {ZERO_SHA256}"),
        format!("+++ signature ed25519 sha256:{upper_hex}"),
        "+++ signature ed25519 sha256:abcd".to_owned(),
        format!("+++ signature ed25519 sha512:{odd_hex}"),
        format!("+++ signature ed25519 sha512:{short_hex}"),
        format!("+++ signature ed25519 sha512:{long_hex}"),
        format!("+++ signature 1ed25519 sha256:{ZERO_SHA256}"),
        format!("+++ signature ed_25519 sha256:{ZERO_SHA256}"),
    ];
    for marker in bad_markers {
        let doc = format!("main {{}}\n\n{marker}\nversion = 1\n");
        let err = split_frontmatter(&doc).unwrap_err();
        assert_eq!(err.issue(), "malformed_section_marker", "{marker}: {err:?}");
        assert_eq!(section_rank(&marker), None, "rank for {marker}");
        assert_eq!(SignatureSection::parse_marker(&marker), None, "parse_marker for {marker}");
    }
}

#[test]
fn non_program_boundaries_remain_intact_when_signed() {
    let test_only = "+++ faber test\ntest \"t\" {}\n";
    let test_signed = signed_doc(test_only, "\n", &handroll::sha256_hex(test_only.as_bytes()), SAMPLE_PAYLOAD);
    let split = split_frontmatter(&test_signed).unwrap();
    assert!(split.is_test_only());
    assert!(!split.has_program);
    assert_eq!(split.signature_sections().len(), 1);

    let ir_only = "+++ sexp hir\n(hir)\n";
    let ir_signed = signed_doc(ir_only, "\n", &handroll::sha256_hex(ir_only.as_bytes()), SAMPLE_PAYLOAD);
    let split = split_frontmatter(&ir_signed).unwrap();
    assert!(split.is_ir_only());
    assert_eq!(split.ir_sections().len(), 1);
    assert_eq!(split.signature_sections().len(), 1);
}

#[test]
fn splicers_refuse_signed_documents() {
    let unsigned = "+++ faber\nmain {}\n";
    let signed = signed_doc(unsigned, "\n", &handroll::sha256_hex(unsigned.as_bytes()), SAMPLE_PAYLOAD);

    for err in [
        splice_hir_section(&signed, ZERO_SHA256, "(hir)").unwrap_err(),
        splice_hir_cache_section(&signed, None, "(hir)").unwrap_err(),
        splice_lean_model_section(&signed, Some(ZERO_SHA256), "-- model").unwrap_err(),
        splice_air_section(&signed, Some(ZERO_SHA256), "(air)").unwrap_err(),
        splice_lir_section(&signed, Some(ZERO_SHA256), "(lir)").unwrap_err(),
    ] {
        assert_eq!(err, FrontmatterError::SignedDocumentImmutable { line: 4 });
        assert_eq!(err.issue(), "signed_document_immutable");
        let diag = source_load_diagnostic("signed.fab", &SourceLoadError::Frontmatter("signed.fab".to_owned(), err));
        assert_eq!(diag.diagnostic_id, Some(DiagnosticId::SignedDocumentImmutable));
    }
}

#[test]
fn every_signature_error_has_a_unique_issue() {
    let errors = [
        FrontmatterError::SectionAfterSignature { line: 5, section: "faber".to_owned() },
        FrontmatterError::SignedDocumentImmutable { line: 4 },
    ];
    let mut issues: Vec<_> = errors.iter().map(FrontmatterError::issue).collect();
    issues.sort_unstable();
    issues.dedup();
    assert_eq!(issues.len(), errors.len());
    assert!(errors.iter().all(|error| !error.issue().is_empty()));
}
