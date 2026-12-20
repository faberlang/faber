//! Registry classification and diagnostic compatibility through the splitter.

use super::{
    DigestPolicy, FrontmatterError, SECTION_SPECS, SectionSpec, SubnamePolicy, parse_marker, section_rank,
    split_frontmatter,
};

#[test]
fn registered_formats_and_legacy_marker_errors() {
    let hash = "a".repeat(64);
    let empty_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let source = format!(
        "+++ toml\nlocale = \"en\"\n+++ license MIT\nlicense\n+++ latex explain\ndocs\n\
         +++ faber\nmain {{}}\n+++ faber test\ntests\n+++ text stdin\nin\n\
         +++ json stdout\n{{}}\n+++ base64 stderr sha256:{empty_hash}\n\
         +++ sexp hir sha256:{hash}\nhir\n+++ sexp air\nair\n+++ sexp mir\nmir\n\
         +++ sexp kir\nkir\n+++ sexp lir\nlir\n+++ lean model sha256:{hash}\nmodel\n\
         +++ lean proof\nproof\n"
    );
    let split = split_frontmatter(&source).unwrap();
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert_eq!(split.body, "main {}\n");
    assert!(split.test.is_some());
    assert_eq!(
        split
            .sections
            .iter()
            .map(|s| (s.format, s.name))
            .collect::<Vec<_>>(),
        [
            ("license", "MIT"),
            ("latex", "explain"),
            ("text", "stdin"),
            ("json", "stdout"),
            ("base64", "stderr"),
            ("sexp", "hir"),
            ("sexp", "air"),
            ("sexp", "mir"),
            ("sexp", "kir"),
            ("sexp", "lir"),
            ("lean", "model"),
            ("lean", "proof"),
        ]
    );
    assert_eq!(split.sections[5].digest, Some(hash.as_str()));
    assert_eq!(split.sections[10].digest, Some(hash.as_str()));
    assert!(split_frontmatter("+++ jsonl stdout\n{}\n+++ faber\nmain {}\n").is_ok());
    for (marker, expected) in [
        ("+++ sexp", "malformed_section_marker"),
        ("+++ sexp xir extra", "unknown_section_name"),
        ("+++ sexp hir sha256:abc", "malformed_section_marker"),
        ("+++ lean", "unknown_section_name"),
        ("+++ lean proof sha256:abc", "malformed_section_marker"),
        ("+++ lean other extra", "unknown_section_name"),
        ("+++ license bad/type", "malformed_section_marker"),
        ("+++ latex wrong", "unknown_section_name"),
        ("+++ text stdout extra", "malformed_section_marker"),
        ("+++ jsonl missing", "unknown_section_name"),
        ("+++ signature", "malformed_section_marker"),
        ("+++ signature ed25519 sha256:abc", "malformed_section_marker"),
        ("+++ faberr", "unknown_section_format"),
    ] {
        let source = format!("{marker}\nx\n+++ faber\nmain {{}}\n");
        let error = split_frontmatter(&source).unwrap_err();
        assert_eq!(error.issue(), expected, "{marker}: {error:?}");
    }
    assert!(matches!(
        split_frontmatter("+++ base64 stdout\n\n+++ faber\nmain {}\n"),
        Err(FrontmatterError::Base64HashMissing { .. })
    ));

    for (marker, rank) in [
        ("+++ toml", 0),
        ("+++ license MIT", 1),
        ("+++ latex explain", 2),
        ("+++ faber", 3),
        ("+++ faber test", 4),
        ("+++ text stdin", 5),
        ("+++ json stdout", 6),
        ("+++ jsonl stderr", 7),
        ("+++ sexp hir", 8),
        ("+++ sexp air", 9),
        ("+++ sexp mir", 10),
        ("+++ sexp kir", 11),
        ("+++ sexp lir", 12),
        ("+++ lean model", 13),
        ("+++ lean proof", 14),
    ] {
        assert_eq!(section_rank(marker), Some(rank), "{marker}");
    }
    assert_eq!(section_rank("+++ base64 stdout sha256:"), Some(6));
    assert_eq!(section_rank(&format!("+++ signature ed25519 sha256:{hash}")), Some(15));
    assert_eq!(section_rank("+++ signature"), None);
    for source in [
        "+++ latex explain\nx\n+++ latex explain\ny\n+++ faber\nmain {}",
        "+++ text stdout\nx\n+++ json stdout\ny\n+++ faber\nmain {}",
        "+++ sexp hir\nx\n+++ sexp hir\ny",
        "+++ license MIT\nx\n+++ license MIT\ny\n+++ faber\nmain {}",
    ] {
        assert!(
            matches!(split_frontmatter(source), Err(FrontmatterError::DuplicateSection { .. })),
            "{source}"
        );
    }
    for (source, expected) in [
        ("+++ faber\n", FrontmatterError::EmptyProgram { line: 1 }),
        ("+++ faber test\n", FrontmatterError::EmptyTest { line: 1 }),
        ("+++ sexp hir\n", FrontmatterError::EmptySexpIrSection { line: 1 }),
        ("+++ lean proof\n", FrontmatterError::EmptyLeanSection { line: 1 }),
        ("+++ license MIT\n", FrontmatterError::EmptyLicenseSection { line: 1 }),
    ] {
        assert_eq!(split_frontmatter(source).unwrap_err(), expected);
    }
    assert!(split_frontmatter("+++ latex explain\n+++ text stdout\n+++ faber\nmain {}\n").is_ok());

    // Override just the registry policies to prove existing parser paths consume them.
    static RESTRICTED: &[SectionSpec] = &[
        SectionSpec { subname: SubnamePolicy::Fixed(&["air"]), digest: DigestPolicy::Forbidden, ..SECTION_SPECS[8] },
        SectionSpec { subname: SubnamePolicy::Fixed(&["model"]), digest: DigestPolicy::Forbidden, ..SECTION_SPECS[9] },
        SectionSpec { subname: SubnamePolicy::Fixed(&["stdin"]), digest: DigestPolicy::Forbidden, ..SECTION_SPECS[7] },
        SectionSpec { subname: SubnamePolicy::Fixed(&[]), ..SECTION_SPECS[2] },
    ];
    for marker in [
        "+++ sexp hir",
        "+++ lean proof",
        "+++ base64 stdout",
        "+++ latex explain",
    ] {
        assert!(
            matches!(parse_marker(marker, 1, RESTRICTED), Err(FrontmatterError::UnknownName { .. })),
            "{marker}"
        );
    }
    for marker in [
        format!("+++ sexp air sha256:{hash}"),
        format!("+++ lean model sha256:{hash}"),
        format!("+++ base64 stdin sha256:{hash}"),
    ] {
        assert!(
            matches!(
                parse_marker(&marker, 1, RESTRICTED),
                Err(FrontmatterError::MalformedMarker { .. })
            ),
            "{marker}"
        );
    }
}
