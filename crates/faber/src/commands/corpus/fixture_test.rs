use super::{
    Fixture, normalize_section_stdin, normalize_section_text, read_input_sections, stdin_stream,
};
use std::fs;
use std::process::Command;

fn section(text: &str) -> Fixture {
    Fixture::Section {
        origin: "case.fab: +++ text stdout".to_owned(),
        text: text.to_owned(),
    }
}

fn section_matches_stdout(golden: &str, actual: &str) -> bool {
    section(golden)
        .read()
        .expect("sections are in memory")
        .stdout_matches(actual.as_bytes())
}

#[test]
fn section_text_ignores_edge_blank_lines_trailing_whitespace_crlf_and_final_newline() {
    let canonical = "total 42";
    for variant in [
        "total 42",
        "total 42\n",
        "total 42\r\n",
        "total 42   \t\n",
        "\n\n  \ntotal 42\n\n\n",
        "\r\n\r\ntotal 42 \r\n\r\n",
    ] {
        assert_eq!(normalize_section_text(variant), canonical, "{variant:?}");
    }
    assert_eq!(
        normalize_section_text("a \r\n\r\n  b\t\n"),
        "a\n\n  b",
        "interior blank lines and leading indentation survive"
    );
    assert_eq!(normalize_section_text(""), "");
    assert_eq!(normalize_section_text(" \n\t\n\r\n"), "");
}

#[test]
fn section_comparison_matches_whitespace_variants_on_both_sides() {
    assert!(section_matches_stdout("total 42\n", "total 42"));
    assert!(section_matches_stdout(
        "\n\ntotal 42   \n\n",
        "total 42\r\n"
    ));
    assert!(section_matches_stdout("a\n\nb", "a  \n\nb \n"));
    assert!(section_matches_stdout("", ""));
}

#[test]
fn section_comparison_rejects_significant_differences() {
    assert!(
        !section_matches_stdout("  total 42", "total 42"),
        "indentation"
    );
    assert!(
        !section_matches_stdout("total  42", "total 42"),
        "spacing inside a line"
    );
    assert!(
        !section_matches_stdout("a\n\nb", "a\nb"),
        "interior blank line"
    );
    assert!(!section_matches_stdout("a\nb", "a\n\nb"), "extra interior");
    assert!(!section_matches_stdout("total 42", "total 43"), "content");
    assert!(
        !section_matches_stdout("cafe\u{301}", "caf\u{e9}"),
        "no Unicode normalization"
    );
}

#[test]
fn section_stderr_uses_the_same_rule_while_file_stderr_stays_byte_exact() {
    let golden = section("warn \n").read().expect("section");
    assert!(golden.stderr_matches(b"warn"));
    assert!(golden.stderr_matches(b"\nwarn\r\n"));
    assert!(!golden.stderr_matches(b"warn!"));

    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("stderr.expected");
    fs::write(&path, b"warn\n").expect("write golden");
    let file = Fixture::File(path).read().expect("file golden");
    assert!(file.stderr_matches(b"warn\n"));
    assert!(!file.stderr_matches(b"warn"), "a file golden is byte-exact");
    assert!(
        file.stdout_matches(b"warn"),
        "a file stdout golden keeps newline-shape insensitivity"
    );
    assert!(
        !file.stdout_matches(b"warn \n"),
        "a file stdout golden keeps trailing spaces significant"
    );
}

#[test]
fn stdin_text_has_one_final_newline_or_is_empty() {
    assert_eq!(
        normalize_section_stdin("10\r\nforty  \n32\n\n\n"),
        "10\nforty\n32\n"
    );
    assert_eq!(normalize_section_stdin("\n\n10"), "10\n");
    assert_eq!(normalize_section_stdin(" \n\r\n"), "");
    assert_eq!(normalize_section_stdin(""), "");
}

#[cfg(unix)]
#[test]
fn section_stdin_reaches_a_child_normalized_and_closed() {
    let stream = stdin_stream(Some(&section("\n10  \r\nforty\n\n"))).expect("section stdin");
    let output = Command::new("cat")
        .stdin(stream)
        .output()
        .expect("cat reads until the stream closes");
    assert_eq!(output.stdout, b"10\nforty\n");
}

#[cfg(unix)]
#[test]
fn absent_stdin_is_empty_and_closed() {
    let stream = stdin_stream(None).expect("null stdin");
    let output = Command::new("cat")
        .stdin(stream)
        .output()
        .expect("cat sees end of input at once");
    assert_eq!(output.stdout, b"");
}

#[cfg(unix)]
#[test]
fn file_stdin_is_streamed_as_written_and_a_missing_file_errors() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("stdin.txt");
    fs::write(&path, b"raw \r\n").expect("write stdin");
    let output = Command::new("cat")
        .stdin(stdin_stream(Some(&Fixture::File(path))).expect("file stdin"))
        .output()
        .expect("cat");
    assert_eq!(output.stdout, b"raw \r\n");
    assert!(stdin_stream(Some(&Fixture::File(dir.path().join("missing")))).is_err());
}

#[test]
fn input_sections_are_collected_with_their_origin_and_raw_payload() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("case.fab");
    fs::write(
        &path,
        "main {\n    print \"x\"\n}\n+++ text stdout\nx  \n\n+++ text stdin\r\nin\r\n",
    )
    .expect("write case");
    let sections = read_input_sections(&path).expect("sections split");
    let Some(Fixture::Section { origin, text }) = sections.stdout else {
        panic!("stdout section expected");
    };
    assert_eq!(text, "x  \n\n");
    assert_eq!(origin, format!("{}: +++ text stdout", path.display()));
    let Some(Fixture::Section { text, .. }) = sections.stdin else {
        panic!("stdin section expected");
    };
    assert_eq!(text, "in\r\n");
    assert!(sections.stderr.is_none());
}

#[test]
fn inputs_without_sections_or_without_a_fab_file_declare_none() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let plain = dir.path().join("plain.fab");
    fs::write(&plain, "main {\n}\n").expect("write plain");
    let sections = read_input_sections(&plain).expect("plain source");
    assert!(sections.stdin.is_none() && sections.stdout.is_none() && sections.stderr.is_none());

    // A package directory and a file that does not exist declare nothing; the executor reports
    // an unreadable input later, as before.
    for input in [dir.path().to_path_buf(), dir.path().join("missing.fab")] {
        let sections = read_input_sections(&input).expect("no sections");
        assert!(sections.stdout.is_none() && sections.stdin.is_none());
    }
}

#[test]
fn a_bad_section_layout_is_an_error_naming_the_file() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("dup.fab");
    fs::write(&path, "main {\n}\n+++ text stdout\na\n+++ text stdout\nb\n")
        .expect("write duplicate");
    let error = read_input_sections(&path).expect_err("duplicate section is refused");
    assert!(error.contains(&path.display().to_string()), "{error}");
}
