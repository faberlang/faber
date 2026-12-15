use super::{
    Fixture, normalize_section_stdin, normalize_section_text, read_input_sections, stdin_stream,
};
use radix::module::driver::SectionFormat;
use std::fs;
use std::process::Command;

fn section(text: &str) -> Fixture {
    section_of(SectionFormat::Text, text.as_bytes())
}

fn section_of(format: SectionFormat, bytes: &[u8]) -> Fixture {
    Fixture {
        origin: format!("case.fab: +++ {} stdout", format.name()),
        format,
        bytes: bytes.to_vec(),
    }
}

fn section_matches_stdout(golden: &str, actual: &str) -> bool {
    section(golden).read().stdout_matches(actual.as_bytes())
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
fn section_stderr_uses_the_same_whitespace_rule_as_stdout() {
    let golden = section("warn \n").read();
    assert!(golden.stderr_matches(b"warn"));
    assert!(golden.stderr_matches(b"\nwarn\r\n"));
    assert!(!golden.stderr_matches(b"warn!"));
}

#[test]
fn an_empty_text_golden_expects_an_exactly_empty_stream_on_both_streams() {
    // Present-but-empty is an oracle, not an absence (operator decision 2026-11-04):
    // the stream must normalize to empty under the section whitespace rule. So
    // whitespace-only output — trailing spaces and tabs, blank lines, CRLF — passes,
    // and any visible character on either stream fails.
    let stdout = section("").read();
    assert!(stdout.stdout_matches(b""));
    assert!(stdout.stdout_matches(b"  \n\t\n\r\n"));
    assert!(!stdout.stdout_matches(b"x"));
    assert!(!stdout.stdout_matches(b"\nx"));
    let stderr = section("").read();
    assert!(stderr.stderr_matches(b""));
    assert!(stderr.stderr_matches(b"\r\n \t \n\n"));
    assert!(!stderr.stderr_matches(b"cave"));
    assert!(!stderr.stderr_matches(b" \ncave"));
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

#[test]
fn input_sections_exclude_the_separator_and_preserve_the_remaining_payload() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("case.fab");
    fs::write(
        &path,
        "main {\n    print \"x\"\n}\n+++ text stdout\nx  \n\n+++ text stdin\r\nin\r\n",
    )
    .expect("write case");
    let sections = read_input_sections(&path).expect("sections split");
    let Some(Fixture { origin, bytes, .. }) = sections.stdout else {
        panic!("stdout section expected");
    };
    assert_eq!(bytes, b"x  \n");
    assert_eq!(origin, format!("{}: +++ text stdout", path.display()));
    let Some(Fixture { bytes, .. }) = sections.stdin else {
        panic!("stdin section expected");
    };
    assert_eq!(bytes, b"in\r\n");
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

fn golden(format: SectionFormat, bytes: &[u8]) -> super::Golden {
    section_of(format, bytes).read()
}

#[test]
fn json_goldens_compare_by_value_and_name_invalid_output() {
    let json = golden(SectionFormat::Json, b"{\"total\": 42, \"items\": [1, 2]}\n");
    assert_eq!(
        json.stdout_mismatch(b"{\"items\":[1,2],\"total\":42.0}"),
        None
    );
    assert_eq!(
        json.stdout_mismatch(b"{\"items\":[2,1],\"total\":42}"),
        Some("stdout mismatch".to_owned())
    );
    let invalid = json
        .stdout_mismatch(b"total 42")
        .expect("invalid output fails");
    assert!(invalid.starts_with("stdout is not valid JSON"), "{invalid}");
}

#[test]
fn jsonl_goldens_compare_line_by_line_and_skip_blank_lines() {
    let jsonl = golden(
        SectionFormat::Jsonl,
        b"{\"id\":1}\n\n{\"id\":2,\"ok\":true}\n",
    );
    assert_eq!(
        jsonl.stdout_mismatch(b"{\"id\": 1}\n{\"ok\": true, \"id\": 2}\n\n"),
        None
    );
    assert_eq!(
        jsonl.stdout_mismatch(b"{\"id\":2,\"ok\":true}\n{\"id\":1}\n"),
        Some("stdout mismatch".to_owned())
    );
    assert_eq!(
        jsonl.stdout_mismatch(b"{\"id\":1}\n"),
        Some("stdout mismatch".to_owned())
    );
    let invalid = jsonl
        .stdout_mismatch(b"{\"id\":1}\nnope\n")
        .expect("invalid line fails");
    assert!(
        invalid.starts_with("stdout line 2 is not valid JSON"),
        "{invalid}"
    );
}

#[test]
fn base64_goldens_compare_exact_bytes_including_binary() {
    let bytes = [0u8, 0xff, b' ', b'\n'];
    let exact = golden(SectionFormat::Base64, &bytes);
    assert_eq!(exact.stdout_mismatch(&bytes), None);
    assert_eq!(
        exact.stdout_mismatch(&bytes[..3]),
        Some("stdout mismatch".to_owned())
    );
    // No whitespace rule: a trailing space or a missing final newline is a difference.
    let exact = golden(SectionFormat::Base64, b"hi \n");
    assert_eq!(
        exact.stdout_mismatch(b"hi"),
        Some("stdout mismatch".to_owned())
    );
}

#[test]
fn base64_stdin_is_fed_byte_for_byte() {
    let bytes = b"  no normalization  \r\n\n";
    let stream =
        stdin_stream(Some(&section_of(SectionFormat::Base64, bytes))).expect("base64 stdin");
    let output = Command::new("cat").stdin(stream).output().expect("run cat");
    assert_eq!(output.stdout, bytes);
}

#[test]
fn sections_of_every_format_load_from_a_fab_input() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("case.fab");
    let payload = b"\x00\x01";
    fs::write(
        &path,
        format!(
            "main {{}}\n+++ json stdout\n{{\"a\": 1}}\n+++ jsonl stderr\n1\n2\n+++ base64 stdin sha256:{}\n{}",
            handroll::sha256_hex(payload),
            handroll::base64::encode_wrapped(payload)
        ),
    )
    .expect("write case");
    let sections = read_input_sections(&path).expect("load sections");
    assert!(matches!(
        sections.stdout,
        Some(Fixture {
            format: SectionFormat::Json,
            ..
        })
    ));
    assert!(matches!(
        sections.stderr,
        Some(Fixture {
            format: SectionFormat::Jsonl,
            ..
        })
    ));
    let Some(Fixture {
        format: SectionFormat::Base64,
        bytes,
        origin,
    }) = sections.stdin
    else {
        panic!("base64 stdin expected");
    };
    assert_eq!(bytes, payload);
    assert!(origin.ends_with("+++ base64 stdin"), "{origin}");

    fs::write(&path, "main {}\n+++ json stdout\n{oops}\n").expect("write case");
    let error = read_input_sections(&path).expect_err("invalid JSON golden");
    assert!(error.contains("not valid JSON"), "{error}");
}

#[test]
fn the_file_header_text_is_kept_raw_for_a_single_file_case() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("case.fab");
    fs::write(
        &path,
        "+++ toml\nlocale = \"en\"\n[case]\nargs = [\"a\"]\n+++ text stdout\nx\n+++ faber\nmain {}\n",
    )
    .expect("write case");
    let sections = read_input_sections(&path).expect("load sections");
    let header = sections.header.expect("header text");
    assert!(
        header.contains("[case]") && header.contains("locale"),
        "{header}"
    );

    let plain = dir.path().join("plain.fab");
    fs::write(&plain, "main {}\n+++ text stdout\nx\n").expect("write plain");
    assert!(
        read_input_sections(&plain)
            .expect("sections")
            .header
            .is_none()
    );
}
