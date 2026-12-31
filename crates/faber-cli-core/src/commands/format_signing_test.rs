//! Signed `.fab` protection tests for `faber format` (`docs/design/document-signing-v1.md`).

use super::format::{
    FormatDoc, RewriteTally, RewriteVerb, format_in_memory_for_mcp, format_session,
    format_single_doc, formatted_source_for_write, header_only_source_for_write,
};
use faber_cli::exit_status;
use radix::module::driver::{reemit_faber, split_frontmatter};
use radix::services::DiagnosticMode;
use std::fs;
use std::num::NonZeroU32;
use std::path::Path;

const ZERO_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const ALT_SHA256: &str = "429d11a1bbcf06923cde1e5186467c4da161898a5e65cf6429aa59bd02243cff";
const SAMPLE_PAYLOAD: &str = "version = 1\nkey = \"faberlang-release-2026-12\"\nrole = \"publisher\"\ncreated = \"2026-12-13T17:00:00Z\"\nsignature = \"AAAA\"\n";
const SECOND_PAYLOAD: &str = "version = 1\nkey = \"faberlang-review-2026-12\"\nrole = \"reviewer\"\ncreated = \"2026-12-13T18:00:00Z\"\nsignature = \"BBBB\"\n";

fn with_signature(unsigned: &str, sep: &str, digest_hex: &str, payload: &str) -> String {
    format!("{unsigned}{sep}+++ signature ed25519 sha256:{digest_hex}\n{payload}")
}

fn canonical_body(path: &Path, source: &str) -> String {
    let session = format_session(path, None, source).expect("format session");
    let pack = session.config.locale_pack.as_ref().expect("locale pack");
    let result = reemit_faber(&session, pack, &path.display().to_string(), source);
    assert!(result.success(), "reemit failed: {:?}", result.diagnostics);
    result.output.expect("reemit output").code
}

#[test]
fn signed_document_already_formatted_is_unchanged() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("clean.fab");
    let unsigned = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n}\n";
    let single_signed = with_signature(unsigned, "\n", ZERO_SHA256, SAMPLE_PAYLOAD);
    let multi_signed = with_signature(&single_signed, "\n", ALT_SHA256, SECOND_PAYLOAD);

    for (label, source) in [("single", &single_signed), ("multi", &multi_signed)] {
        let split = split_frontmatter(source).expect("split signed source");
        assert!(
            !split.signature_sections().is_empty(),
            "{label}: expected signature section"
        );
        fs::write(&path, source).expect("write signed fixture");
        let body = canonical_body(&path, source);

        let written = formatted_source_for_write(&path, source, &body).expect("no-op format");
        assert_eq!(&written, source, "{label}: bytes must be identical");

        match format_single_doc(&path, source, None, DiagnosticMode::Normal, false)
            .expect("no-op format_single_doc")
        {
            FormatDoc::Full(doc) => assert_eq!(&doc, source, "{label}: full doc byte mismatch"),
            other => panic!("{label}: expected FormatDoc::Full, got {other:?}"),
        }

        let mcp = format_in_memory_for_mcp("clean.fab", source, None).expect("no-op mcp format");
        assert_eq!(&mcp, source, "{label}: mcp bytes must be identical");
        assert_eq!(fs::read_to_string(&path).expect("read fixture"), *source);
    }
}

#[test]
fn signed_document_mutation_is_refused_with_e1978() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("drift.fab");

    let body_drift = with_signature(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
        "\n",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    let header_drift = with_signature(
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n}\n",
        "\n",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    let separator_drift = with_signature(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n}\n",
        "",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    let legacy_header_drift = with_signature(
        "+++\nlocale = \"en\"\n+++\nmain {\n}\n",
        "\n",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    let stale_ir_drift = with_signature(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ sexp hir\n(hir)\n",
        "\n",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );

    for (label, source) in [
        ("body_drift", &body_drift),
        ("header_drift", &header_drift),
        ("separator_drift", &separator_drift),
        ("legacy_header_drift", &legacy_header_drift),
        ("stale_ir_drift", &stale_ir_drift),
    ] {
        fs::write(&path, source).expect("write fixture");
        let body = canonical_body(&path, source);

        let err = formatted_source_for_write(&path, source, &body)
            .expect_err(&format!("{label}: must refuse signed mutation"));
        assert!(
            err.contains("E1978") && err.contains("signature trailer"),
            "{label}: unexpected error message: {err}"
        );

        let mcp_err = format_in_memory_for_mcp("drift.fab", source, None)
            .expect_err(&format!("{label}: mcp must refuse signed mutation"));
        assert!(
            mcp_err.contains("E1978"),
            "{label}: unexpected mcp error: {mcp_err}"
        );

        let status = format_single_doc(&path, source, None, DiagnosticMode::Normal, false)
            .expect_err(&format!("{label}: format_single_doc must refuse"));
        assert_eq!(status, exit_status::DATA_ERROR, "{label}: exit status");

        let mut tally = RewriteTally::new(RewriteVerb::FORMAT);
        tally.refuse(status);
        assert_eq!(tally.refused, 1, "{label}: refused count");
        assert_eq!(tally.changed, 0, "{label}: changed count");
        assert_eq!(
            tally.refusal_status(),
            exit_status::DATA_ERROR,
            "{label}: tally status"
        );
        assert_eq!(
            fs::read_to_string(&path).expect("read fixture"),
            *source,
            "{label}: file must remain byte-identical"
        );
    }

    let long_unsigned = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn sum(f32 alpha, f32 beta, f32 gamma) → f32 {\n    return alpha + beta + gamma\n}\n";
    let long_signed = with_signature(long_unsigned, "\n", ZERO_SHA256, SAMPLE_PAYLOAD);
    fs::write(&path, &long_signed).expect("write long fixture");
    let wrap_err = format_single_doc(
        &path,
        &long_signed,
        NonZeroU32::new(20),
        DiagnosticMode::Normal,
        false,
    )
    .expect_err("width wrap must refuse signed mutation");
    assert_eq!(wrap_err, exit_status::DATA_ERROR);
    assert_eq!(
        fs::read_to_string(&path).expect("read long fixture"),
        long_signed
    );
}

#[test]
fn signed_document_header_only_fallback_protects_trailers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("broken.fab");

    let clean_broken = with_signature(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let x ←\n}\n",
        "\n",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    fs::write(&path, &clean_broken).expect("write clean broken fixture");
    let header_doc = header_only_source_for_write(&path, &clean_broken)
        .expect("already-canonical signed header-only doc should stay ok");
    assert_eq!(header_doc, clean_broken);
    match format_single_doc(&path, &clean_broken, None, DiagnosticMode::Normal, false)
        .expect("already-canonical header-only fallback")
    {
        FormatDoc::HeaderOnly { document, .. } => assert_eq!(document, clean_broken),
        other => panic!("expected FormatDoc::HeaderOnly, got {other:?}"),
    }

    let dirty_header_broken = with_signature(
        "+++ toml\nlocale = \"en\"\n+++ faber\nmain {\n    let x ←\n}\n",
        "\n",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    let dirty_sep_broken =
        with_signature("main {\n    let x ←\n}\n", "", ZERO_SHA256, SAMPLE_PAYLOAD);
    let bad_locale_dirty_header = with_signature(
        "+++ toml\nlocale = 123\n+++ faber\nmain {\n}\n",
        "\n",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    for (label, source) in [
        ("dirty_header_broken", &dirty_header_broken),
        ("dirty_sep_broken", &dirty_sep_broken),
        ("bad_locale_dirty_header", &bad_locale_dirty_header),
    ] {
        fs::write(&path, source).expect("write broken fixture");
        let err = header_only_source_for_write(&path, source)
            .expect_err(&format!("{label}: header-only must refuse signed rewrite"));
        assert!(
            err.contains("E1978") && err.contains("signature trailer"),
            "{label}: unexpected header-only error: {err}"
        );
        let status = format_single_doc(&path, source, None, DiagnosticMode::Normal, false)
            .expect_err(&format!("{label}: format_single_doc must refuse"));
        assert_eq!(status, exit_status::DATA_ERROR, "{label}: exit status");
        assert_eq!(fs::read_to_string(&path).expect("read fixture"), *source);
    }

    let unknown_section_signed = with_signature(
        "+++ toml\nlocale = \"en\"\n\n+++ bogus\npayload\n\n+++ faber\nmain {}\n",
        "",
        ZERO_SHA256,
        SAMPLE_PAYLOAD,
    );
    fs::write(&path, &unknown_section_signed).expect("write unknown section fixture");
    let status = format_single_doc(
        &path,
        &unknown_section_signed,
        None,
        DiagnosticMode::Normal,
        false,
    )
    .expect_err("unknown section signed doc must not enter layout-only recovery");
    assert_eq!(status, exit_status::DATA_ERROR);
    assert_eq!(
        fs::read_to_string(&path).expect("read unknown fixture"),
        unknown_section_signed
    );
}
