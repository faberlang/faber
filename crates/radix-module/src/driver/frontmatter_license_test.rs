#![cfg(feature = "private-tests")]
//! Tests for `+++ license <type>` sections: marker syntax, the once-per-type rule, empty payloads,
//! and that a license never joins the program.
//!
//! Contract: each license is a borrowed [`LicenseSection`] addressing the original bytes; a
//! malformed marker, a repeated type, an empty payload and a license-only file are each a named
//! [`FrontmatterError`] variant.

use super::{FrontmatterError, LicenseSection, SectionFormat, SectionStream, split_frontmatter};

fn split_error(source: &str) -> FrontmatterError {
    split_frontmatter(source).expect_err("source should be rejected")
}

/// The license slice must be exactly the bytes its offset addresses.
fn assert_addresses_source(source: &str, license: &LicenseSection<'_>) {
    let start = license.byte_offset as usize;
    assert_eq!(&source[start..start + license.content.len()], license.content);
}

#[test]
fn license_marker_classification() {
    for license_type in [
        "mit",
        "Apache-2.0",
        "BSD-3-Clause",
        "GPL-3.0-or-later",
        "LicenseRef-vendor_1.0+build",
    ] {
        let marker = format!("+++ license {license_type}");
        assert_eq!(LicenseSection::parse_marker(&marker), Some(license_type));
    }
    for invalid in [
        "+++ license",
        "+++ license ",
        "+++ license mit extra",
        "+++ license  mit",
        "+++ license\tmit",
        "+++  license mit",
        "+++license mit",
        "+++ license mit/x",
        "+++ license MIT License",
        "+++ license μ",
        "+++ licenses mit",
    ] {
        assert_eq!(LicenseSection::parse_marker(invalid), None, "{invalid:?}");
    }
}

#[test]
fn license_sections_are_exposed_in_file_order_outside_the_program() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ license mit\nMIT License\n\nCopyright (c) 2026\n\n+++ faber\nmain {}\n\n+++ license apache-2.0\nApache License 2.0\n\n+++ text stdout\nok\n\n+++ faber test\ncheck {}\n";
    let split = split_frontmatter(source).expect("licenses split");
    let types: Vec<&str> = split
        .license_sections()
        .into_iter()
        .map(|license| license.license_type)
        .collect();
    assert_eq!(types, ["mit", "apache-2.0"]);
    assert_eq!(
        split.license_sections()[0],
        LicenseSection {
            license_type: "mit",
            content: "MIT License\n\nCopyright (c) 2026\n",
            byte_offset: 40,
            line: 4,
        }
    );
    assert_eq!(split.license_sections()[1].content, "Apache License 2.0\n");
    assert_eq!(split.license_sections()[1].line, 12);
    for license in &split.license_sections() {
        assert_addresses_source(source, license);
    }
    // The header, program, fixture and tests keep their exact slices: no license joins them.
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert_eq!(split.body, "main {}\n");
    assert_eq!(
        split.body_byte_offset as usize,
        source.find("main {}\n").expect("program offset")
    );
    assert_eq!(split.test.map(|test| test.content), Some("check {}\n"));
    assert_eq!(
        split
            .stream_sections()
            .into_iter()
            .map(|section| section.content)
            .collect::<Vec<_>>(),
        ["ok\n"]
    );
}

#[test]
fn license_payload_keeps_crlf_and_inner_blank_lines() {
    let source = "+++ license mit\r\nMIT License\r\n\r\nCopyright (c) 2026\r\n\r\n\r\n+++ faber\r\nmain {}\r\n";
    let split = split_frontmatter(source).expect("crlf split");
    // Only the one separator line before the marker goes; the earlier blank line stays content.
    assert_eq!(
        split.license_sections()[0].content,
        "MIT License\r\n\r\nCopyright (c) 2026\r\n\r\n"
    );
    assert_eq!(split.license_sections()[0].line, 1);
    assert_addresses_source(source, &split.license_sections()[0]);
}

#[test]
fn malformed_license_markers_are_refused() {
    for marker in [
        "+++ license",
        "+++ license ",
        "+++ license mit extra",
        "+++ license  mit",
        "+++ license mit/x",
        "+++ license MIT License",
    ] {
        assert_eq!(
            split_error(&format!("+++ faber\nmain {{}}\n\n{marker}\ntext\n")),
            FrontmatterError::MalformedMarker { line: 4, marker: marker.to_owned() },
            "{marker:?}"
        );
    }
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ license\tmit\ntext\n"),
        FrontmatterError::MalformedMarker { line: 4, marker: "+++ license\tmit".to_owned() }
    );
}

#[test]
fn repeated_license_type_is_refused_and_distinct_types_may_repeat() {
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ license mit\na\n\n+++ license mit\nb\n"),
        FrontmatterError::DuplicateSection { line: 7, section: "license mit".to_owned() }
    );
    // A repeat is reported before its payload is judged.
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ license mit\na\n\n+++ license mit\n\n"),
        FrontmatterError::DuplicateSection { line: 7, section: "license mit".to_owned() }
    );
    // Types compare as exact strings, so another spelling is another license.
    let distinct = split_frontmatter("+++ license mit\na\n\n+++ license MIT\nb\n\n+++ faber\nmain {}\n")
        .expect("distinct license types may repeat");
    assert_eq!(
        distinct
            .license_sections()
            .into_iter()
            .map(|license| license.license_type)
            .collect::<Vec<_>>(),
        ["mit", "MIT"]
    );
    assert_eq!(distinct.body, "main {}\n");
}

#[test]
fn empty_license_section_is_refused() {
    for source in [
        "+++ faber\nmain {}\n\n+++ license mit\n   \n",
        "+++ faber\nmain {}\n\n+++ license mit\n\n",
        "+++ faber\nmain {}\n\n+++ license mit",
        "+++ faber\nmain {}\n\n+++ license mit\r\n \r\n",
    ] {
        assert_eq!(
            split_error(source),
            FrontmatterError::EmptyLicenseSection { line: 4 },
            "{source:?}"
        );
    }
    let error = FrontmatterError::EmptyLicenseSection { line: 4 };
    assert_eq!(error.issue(), "empty_license_section");
    assert_eq!(error.line(), Some(4));
    assert_eq!(error.facts(), Vec::new());
}

#[test]
fn license_only_file_still_requires_a_program() {
    assert_eq!(split_error("+++ license mit\nMIT License\n"), FrontmatterError::MissingProgram);
    assert_eq!(
        split_error("+++ license mit\nMIT License\n\n+++ license apache-2.0\nApache 2.0\n"),
        FrontmatterError::MissingProgram
    );
    assert_eq!(
        split_error("+++ toml\nlocale = \"en\"\n\n+++ license mit\nMIT License\n"),
        FrontmatterError::MissingProgram
    );
    assert_eq!(FrontmatterError::MissingProgram.issue(), "missing_faber_section");
    // Like every other non-Faber section, a license may accompany an IR-only file.
    let ir_only = split_frontmatter("+++ license mit\nMIT License\n\n+++ sexp hir\n(a)\n").expect("IR-only file");
    assert!(ir_only.is_ir_only());
    assert_eq!(ir_only.license_sections().len(), 1);
}

/// The behavior corpus case is well-formed for the real splitter: both licenses are exposed in
/// file order and address their own bytes, while the program and the stdout oracle keep slices
/// of their own.
#[test]
fn license_section_corpus_case_splits_with_both_licenses() {
    let source: &str = include_str!("../../../../corpus/behavior/license-section/main.fab");
    let split = split_frontmatter(source).expect("license-section case splits");
    let types: Vec<&str> = split
        .license_sections()
        .into_iter()
        .map(|license| license.license_type)
        .collect();
    assert_eq!(types, ["mit", "apache-2.0"]);
    for license in &split.license_sections() {
        assert_addresses_source(source, license);
        assert!(license.content.starts_with("SPDX-License-Identifier: "));
    }
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert!(split.body.starts_with("import from \"norma:console\"\n"));
    assert!(split.body.ends_with("}\n"));
    assert!(!split.body.contains("SPDX-License-Identifier"));
    assert!(split.test.is_none());
    let stdout = split
        .stream_sections()
        .into_iter()
        .next()
        .expect("stdout oracle");
    assert_eq!((stdout.stream, stdout.format), (SectionStream::Stdout, SectionFormat::Text));
    assert_eq!(stdout.content, "42\n");
}
