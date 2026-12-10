//! Tests for parsed file-frontmatter accessors (sectio, group, package, locale, etc.).
//!
//! Contract: accessors return `Some` for present keys of the expected type and `None` for absent or type-mismatched keys.

use super::parse_file_frontmatter;

#[test]
fn empty_frontmatter_text_deserializes_to_empty_table() {
    let parsed = parse_file_frontmatter("").expect("empty");
    assert!(parsed.as_table().is_empty());
    assert_eq!(parsed.group(), None);
    assert_eq!(parsed.sectio(), None);
}

#[test]
fn parses_package_tooling_keys_via_accessors() {
    let parsed = parse_file_frontmatter(
        r#"
group = "exempla.directiva"
sectio = "smoke"

[package]
name = "demo"
version = "0.1.0"

[build]
target = "rust"

[dependentia.norma]
via = "library/norma"

[probanda]
tags = ["smoke", "integration"]
"#,
    )
    .expect("parse");

    assert_eq!(parsed.group(), Some("exempla.directiva"));
    assert_eq!(parsed.sectio(), Some("smoke"));
    assert_eq!(parsed.package_name(), Some("demo"));
    assert_eq!(parsed.build_target(), Some("rust"));
    assert_eq!(parsed.dependentia_via("norma"), Some("library/norma"));
    assert_eq!(parsed.probanda_tags(), vec!["smoke".to_owned(), "integration".to_owned()]);
}

#[test]
fn explain_parity_keys_are_accepted() {
    let parsed = parse_file_frontmatter(
        r#"
term = "discerne"
kind = "keyword"
category = "control-flow"
summary = "Starts an exhaustive pattern match."
syntax = "discerne <subject> <block>"
related = ["discretio", "casu"]
"#,
    )
    .expect("parse");

    assert_eq!(parsed.get("term").and_then(|v| v.as_str()), Some("discerne"));
    assert_eq!(parsed.get("kind").and_then(|v| v.as_str()), Some("keyword"));
    assert_eq!(
        parsed
            .get("related")
            .and_then(|v| v.as_array())
            .map(std::vec::Vec::len),
        Some(2)
    );
    assert_eq!(parsed.group(), None);
}

#[test]
fn package_and_examples_keys_coexist() {
    let parsed = parse_file_frontmatter(
        r#"
sectio = "smoke"
term = "directiva"
syntax = "fabFile := frontmatter? program"
"#,
    )
    .expect("parse");

    assert_eq!(parsed.sectio(), Some("smoke"));
    assert_eq!(parsed.get("term").and_then(|v| v.as_str()), Some("directiva"));
}

#[test]
fn locale_accessor_returns_present_value() {
    let parsed = parse_file_frontmatter(r#"locale = "zh-Hans""#).expect("parse");
    assert_eq!(parsed.locale(), Some("zh-Hans"));
}

#[test]
fn locale_accessor_returns_none_when_absent() {
    let parsed = parse_file_frontmatter(r#"sectio = "smoke""#).expect("parse");
    assert_eq!(parsed.locale(), None);
}

#[test]
fn locale_result_returns_ok_for_valid_string() {
    let parsed = parse_file_frontmatter(r#"locale = "zh-Hans""#).expect("parse");
    assert_eq!(parsed.locale_result(), Some(Ok("zh-Hans")));
}

#[test]
fn locale_result_returns_err_for_non_string() {
    let parsed = parse_file_frontmatter("locale = 42").expect("parse");
    assert_eq!(parsed.locale_result(), Some(Err(())));
}

#[test]
fn locale_result_returns_none_when_absent() {
    let parsed = parse_file_frontmatter(r#"sectio = "smoke""#).expect("parse");
    assert_eq!(parsed.locale_result(), None);
}

#[test]
fn group_accessor_returns_none_for_non_string_value() {
    let parsed = parse_file_frontmatter("group = 42").expect("parse");
    assert_eq!(parsed.group(), None);
}

#[test]
fn slice_accessor_returns_none_for_non_string_value() {
    let parsed = parse_file_frontmatter("sectio = [\"a\", \"b\"]").expect("parse");
    assert_eq!(parsed.sectio(), None);
}

#[test]
fn probanda_first_tag_skips_non_strings_and_preserves_empty_strings() {
    let parsed = parse_file_frontmatter("[probanda]\ntags = [42, \"first\", \"second\"]").expect("parse");
    assert_eq!(parsed.probanda_first_tag().as_deref(), Some("first"));

    let parsed = parse_file_frontmatter("[probanda]\ntags = [42, \"\"]").expect("parse");
    assert_eq!(parsed.probanda_first_tag().as_deref(), Some(""));
}

#[test]
fn package_name_accessor_returns_none_for_empty_table() {
    let parsed = parse_file_frontmatter("[package]").expect("parse");
    assert_eq!(parsed.package_name(), None);
}

#[test]
fn edition_accessor_and_result_handle_string_non_string_and_absent() {
    let valid = parse_file_frontmatter(r#"edition = "hyginus""#).expect("parse");
    assert_eq!(valid.edition(), Some("hyginus"));
    assert_eq!(valid.edition_result(), Some(Ok("hyginus")));

    let non_string = parse_file_frontmatter("edition = 2026").expect("parse");
    assert_eq!(non_string.edition(), None);
    assert_eq!(non_string.edition_result(), Some(Err(())));

    let absent = parse_file_frontmatter(r#"sectio = "smoke""#).expect("parse");
    assert_eq!(absent.edition(), None);
    assert_eq!(absent.edition_result(), None);
}

#[test]
fn faber_version_accessor_and_result_handle_string_non_string_and_absent() {
    let valid = parse_file_frontmatter(r#"faber = "1.34.0 ‥ 2.0.0""#).expect("parse");
    assert_eq!(valid.faber_version(), Some("1.34.0 ‥ 2.0.0"));
    assert_eq!(valid.faber_version_result(), Some(Ok("1.34.0 ‥ 2.0.0")));

    let non_string = parse_file_frontmatter("faber = 134").expect("parse");
    assert_eq!(non_string.faber_version(), None);
    assert_eq!(non_string.faber_version_result(), Some(Err(())));

    let absent = parse_file_frontmatter(r#"locale = "en""#).expect("parse");
    assert_eq!(absent.faber_version(), None);
    assert_eq!(absent.faber_version_result(), None);
}

#[test]
fn faber_version_req_parses_matches_and_rejects_invalid_constraints() {
    use super::{FaberVersion, FaberVersionReq};

    let v133 = FaberVersion::new(1, 33, 0);
    let v134 = FaberVersion::new(1, 34, 0);
    let v138 = FaberVersion::new(1, 38, 0);
    let v200 = FaberVersion::new(2, 0, 0);

    // Exact single version.
    let exact = FaberVersionReq::parse("1.34.0").expect("exact");
    assert_eq!(exact, FaberVersionReq::Exact(v134));
    assert_eq!(exact.to_string(), "1.34.0");
    assert!(!exact.matches(v133));
    assert!(exact.matches(v134));
    assert!(!exact.matches(v138));

    // Open-ended minimum (both `‥ ∞` and `… ∞`, spaced or tight).
    for raw in ["1.34.0 ‥ ∞", "1.34.0‥∞", "1.34.0 … ∞", "1.34.0…∞"] {
        let min = FaberVersionReq::parse(raw).expect(raw);
        assert_eq!(min, FaberVersionReq::AtLeast(v134));
        assert_eq!(min.to_string(), "1.34.0 ‥ ∞");
        assert!(!min.matches(v133));
        assert!(min.matches(v134));
        assert!(min.matches(v200));
    }

    // Half-open range (`‥`).
    for raw in ["1.34.0 ‥ 2.0.0", "1.34.0‥2.0.0"] {
        let req = FaberVersionReq::parse(raw).expect(raw);
        assert_eq!(req, FaberVersionReq::HalfOpen { lower: v134, upper: v200 });
        assert_eq!(req.to_string(), "1.34.0 ‥ 2.0.0");
        assert!(!req.matches(v133));
        assert!(req.matches(v134));
        assert!(req.matches(v138));
        assert!(!req.matches(v200));
    }

    // Inclusive range (`…`), including single-point inclusive.
    let inc = FaberVersionReq::parse("1.34.0 … 1.38.0").expect("inclusive");
    assert_eq!(inc, FaberVersionReq::Inclusive { lower: v134, upper: v138 });
    assert_eq!(inc.to_string(), "1.34.0 … 1.38.0");
    assert!(!inc.matches(v133));
    assert!(inc.matches(v134));
    assert!(inc.matches(v138));
    assert!(!inc.matches(v200));
    assert!(
        FaberVersionReq::parse("1.34.0 … 1.34.0")
            .expect("singleton")
            .matches(v134)
    );

    // Toolchain parser tolerates prerelease/build metadata.
    assert_eq!(FaberVersion::parse_toolchain("1.34.0-rc.1+abc"), Some(v134));

    // Rejected inputs.
    for invalid in [
        "",
        "   ",
        "1.34",
        "1.34.0.0",
        "01.34.0",
        "^1.34.0",
        ">=1.34.0",
        "1.34.0..2.0.0",
        "1.34.0...2.0.0",
        "1.34.0 ‥ 1.34.0",
        "2.0.0 ‥ 1.34.0",
        "2.0.0 … 1.34.0",
        "∞ ‥ 2.0.0",
        "-∞ ‥ 2.0.0",
        "1.34.0 ‥ 1.35.0 ‥ 2.0.0",
        "1.34.0 ‥",
    ] {
        assert_eq!(FaberVersionReq::parse(invalid), None, "{invalid:?}");
    }
}
