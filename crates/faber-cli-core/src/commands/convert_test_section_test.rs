//! Regression tests for `faber convert` on multi-section documents containing `+++ faber test`
//! sections.
//!
//! Covers:
//! - `en -> la -> en` round-trip of `+++ faber` + `+++ faber test` + preserved `+++ text stdout`
//! - real `faber test` analysis and Cranelift JIT execution on the converted Latin document
//! - idempotency of converting an already-converted multi-section document
//! - test-only documents (`+++ toml` + `+++ faber test` without `+++ faber`)
//! - reversed section order (`+++ faber test` before `+++ faber`) and inline + section tests
//! - fail-closed refusal when `+++ faber test` cannot be converted or when duplicate `+++ faber test`
//!   sections appear

use radix::module::driver::{Config, split_frontmatter};
use std::fs;

fn convert_doc(
    path: &std::path::Path,
    to: &str,
    from: Option<&str>,
    source: &str,
) -> Result<String, i32> {
    super::super::format::convert_single_doc(
        path,
        to,
        from,
        source,
        radix::services::DiagnosticMode::Normal,
        false,
    )
}

#[cfg(all(unix, feature = "run"))]
fn run_faber_test_on(path: &std::path::Path) -> proba::ProbaReport {
    let (report, unmatched, _) = super::super::test::run_package_with_options(
        &Config::default(),
        path,
        &super::super::test::TestRunOptions::default(),
        None,
        false,
        false,
    )
    .unwrap_or_else(|failure| panic!("faber test failed for {}: {failure}", path.display()));
    assert!(!unmatched, "standalone test run must not be unmatched");
    report
}

#[test]
fn convert_multi_section_en_to_la_roundtrips_and_passes_faber_test() {
    let dir = tempfile::tempdir().expect("temp dir");
    let source_path = dir.path().join("add.fab");
    let en_source = r#"+++ toml
locale = "en"
+++ faber
@ public
fn add(signed a, signed b) → signed {
    return a + b
}

@ public
class Counter {
    @ private
    mut signed value

    fn current() → signed {
        return self.value
    }
}
+++ faber test
describe "add" {
    test "ok" {
        assert add(1, 2) ≡ 3
    }

    test "colocated private field" {
        mut Counter c ← Counter { value = 4 }
        assert c.value ≡ 4
        assert c.current() ≡ 4
    }
}
+++ text stdout
preserved fixture payload
"#;
    fs::write(&source_path, en_source).expect("write source");

    let latin = convert_doc(&source_path, "la", None, en_source).expect("convert en -> la");
    assert!(latin.contains("locale = \"la\""), "{latin}");
    assert!(latin.contains("+++ faber\n"), "{latin}");
    assert!(latin.contains("+++ faber test\n"), "{latin}");
    assert!(
        latin.contains("+++ text stdout\npreserved fixture payload\n"),
        "stream section must stay untouched:\n{latin}"
    );

    let split = split_frontmatter(&latin).expect("converted document splits cleanly");
    assert!(split.has_program);
    assert!(
        split.body.contains("functio add("),
        "program body:\n{}",
        split.body
    );
    let test_section = split.test.expect("converted document retains test section");
    assert!(
        test_section.content.contains("probandum \"add\""),
        "test section must convert to Latin:\n{}",
        test_section.content
    );
    assert!(
        test_section.content.contains("proba \"ok\""),
        "test section must convert to Latin:\n{}",
        test_section.content
    );
    assert!(
        !test_section.content.contains("describe ")
            && !test_section.content.contains("test ")
            && !test_section.content.contains("assert "),
        "source-locale keywords must not remain in test section:\n{}",
        test_section.content
    );

    // Converted Latin file must analyze and pass real `faber test` execution (no E0510).
    let latin_path = dir.path().join("add_la.fab");
    fs::write(&latin_path, &latin).expect("write converted latin file");
    let analyzed =
        faber_cli::package::analyze_package_for_tests(&Config::default(), &latin_path, None)
            .unwrap_or_else(|diags| {
                panic!("converted Latin file must pass test analysis:\n{latin}\n{diags:?}")
            });
    assert!(
        analyzed
            .nodes
            .values()
            .any(|unit| unit.path.to_string_lossy().ends_with("::test")),
        "package test analysis must include the converted test-section unit"
    );
    #[cfg(all(unix, feature = "run"))]
    {
        let report = run_faber_test_on(&latin_path);
        assert!(
            report.success(),
            "converted Latin tests must pass: {report:?}"
        );
        assert_eq!(report.passed(), 2, "{report:?}");
    }

    // Re-converting the already-Latin file to Latin must be byte-identical (idempotent).
    let latin_again = convert_doc(&latin_path, "la", None, &latin).expect("idempotent la -> la");
    assert_eq!(latin_again, latin, "conversion must be idempotent");

    // Round-trip back to English and verify `faber test` still passes.
    let back_en = convert_doc(&latin_path, "en", None, &latin).expect("convert la -> en");
    let back_split = split_frontmatter(&back_en).expect("round-tripped English splits cleanly");
    let back_test = back_split
        .test
        .expect("round-tripped English retains test section");
    assert!(
        back_test.content.contains("describe \"add\""),
        "{}",
        back_test.content
    );
    assert!(
        back_test.content.contains("test \"ok\""),
        "{}",
        back_test.content
    );
    assert!(
        back_test.content.contains("assert add(1, 2) ≡ 3"),
        "{}",
        back_test.content
    );

    let back_path = dir.path().join("add_back_en.fab");
    fs::write(&back_path, &back_en).expect("write round-tripped English file");
    #[cfg(all(unix, feature = "run"))]
    {
        let report = run_faber_test_on(&back_path);
        assert!(
            report.success(),
            "round-tripped English tests must pass: {report:?}"
        );
        assert_eq!(report.passed(), 2, "{report:?}");
    }
}

#[test]
fn convert_test_only_file_converts_without_fabricating_program_section() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("only_test.fab");
    let en_source = r#"+++ toml
locale = "en"

+++ faber test
describe "math" {
    test "sum" {
        assert 2 + 2 ≡ 4
    }
}
"#;
    fs::write(&path, en_source).expect("write test-only source");

    let latin = convert_doc(&path, "la", None, en_source).expect("convert test-only en -> la");
    assert!(latin.contains("locale = \"la\""), "{latin}");
    assert!(
        !latin.contains("+++ faber\n"),
        "test-only file must not gain an empty +++ faber section:\n{latin}"
    );
    let split = split_frontmatter(&latin).expect("converted test-only splits cleanly");
    assert!(!split.has_program);
    let test = split.test.expect("retains test section");
    assert!(
        test.content.contains("probandum \"math\""),
        "{}",
        test.content
    );
    assert!(test.content.contains("proba \"sum\""), "{}", test.content);

    let latin_path = dir.path().join("only_test_la.fab");
    fs::write(&latin_path, &latin).expect("write converted test-only");
    #[cfg(all(unix, feature = "run"))]
    {
        let report = run_faber_test_on(&latin_path);
        assert!(
            report.success(),
            "converted test-only file must pass faber test: {report:?}"
        );
        assert_eq!(report.passed(), 1, "{report:?}");
    }
}

#[test]
fn convert_reversed_section_order_and_inline_plus_section_tests() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("both.fab");
    let en_source = r#"+++ faber test
test "section test" {
    assert inc(4) ≡ 5
}

+++ faber
@ public
fn inc(signed n) → signed {
    return n + 1
}

test "inline test" {
    assert inc(1) ≡ 2
}

+++ text stdout
keep me verbatim
"#;
    fs::write(&path, en_source).expect("write source");

    let latin = convert_doc(&path, "la", Some("en"), en_source).expect("convert en -> la");
    let split = split_frontmatter(&latin).expect("converted splits cleanly");
    assert!(latin.starts_with("+++ toml\nlocale = \"la\"\n"), "{latin}");
    assert!(
        split.body.contains("proba \"inline test\""),
        "inline test:\n{}",
        split.body
    );
    let test_section = split.test.expect("retains test section");
    assert!(
        test_section.content.contains("proba \"section test\""),
        "section test:\n{}",
        test_section.content
    );
    assert!(
        latin.contains("+++ text stdout\nkeep me verbatim\n"),
        "{latin}"
    );

    let latin_path = dir.path().join("both_la.fab");
    fs::write(&latin_path, &latin).expect("write converted");
    #[cfg(all(unix, feature = "run"))]
    {
        let report = run_faber_test_on(&latin_path);
        assert!(
            report.success(),
            "inline + section tests must pass: {report:?}"
        );
        assert_eq!(report.passed(), 2, "{report:?}");
    }
}

#[test]
fn convert_fails_closed_when_test_section_is_invalid_or_reaches_private_fn() {
    let dir = tempfile::tempdir().expect("temp dir");

    // Module-private top-level fn referenced from `+++ faber test` (E0509).
    let private_path = dir.path().join("private_reach.fab");
    let private_source = r#"+++ toml
locale = "en"
+++ faber
fn add(signed a, signed b) → signed { return a + b }
+++ faber test
describe "add" {
    test "ok" {
        assert add(1, 2) ≡ 3
    }
}
"#;
    fs::write(&private_path, private_source).expect("write private reach fixture");
    assert!(
        convert_doc(&private_path, "la", None, private_source).is_err(),
        "test section reaching module-private top-level fn must fail closed rather than emitting broken output"
    );

    // Unresolved identifier in `+++ faber test`.
    let broken_path = dir.path().join("broken_test.fab");
    let broken_source = r#"+++ toml
locale = "en"
+++ faber
@ public
fn add(signed a, signed b) → signed { return a + b }
+++ faber test
test "broken" {
    assert missing_symbol(1, 2) ≡ 3
}
"#;
    fs::write(&broken_path, broken_source).expect("write broken test fixture");
    assert!(
        convert_doc(&broken_path, "la", None, broken_source).is_err(),
        "invalid test section must fail closed"
    );

    // Duplicate `+++ faber test` sections are rejected by frontmatter splitting.
    let dup_path = dir.path().join("dup_test.fab");
    let dup_source = r#"+++ toml
locale = "en"
+++ faber
main { pass }
+++ faber test
test "one" { assert true }
+++ faber test
test "two" { assert true }
"#;
    fs::write(&dup_path, dup_source).expect("write duplicate test fixture");
    assert!(
        convert_doc(&dup_path, "la", None, dup_source).is_err(),
        "duplicate +++ faber test sections must fail closed"
    );
}
