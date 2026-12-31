use super::*;
use std::io::Cursor;

#[test]
fn bounded_reader_rejects_input_after_limit_without_reading_the_rest() {
    let input = Cursor::new(b"abcdef".to_vec());

    let error = read_utf8_with_limit(input, "test source", 5).expect_err("sixth byte exceeds cap");

    assert_eq!(error.status, faber_cli::exit_status::DATA_ERROR);
}

#[test]
fn bounded_reader_accepts_input_at_limit() {
    let input = Cursor::new(b"abcde".to_vec());

    let source = read_utf8_with_limit(input, "test source", 5).expect("exact limit is accepted");

    assert_eq!(source, "abcde");
}

#[test]
fn file_source_rejects_sparse_file_over_package_limit() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("oversized.fab");
    let file = File::create(&path).expect("create source");
    file.set_len(MAX_PACKAGE_SOURCE_BYTES + 1)
        .expect("size sparse source");
    drop(file);

    let error = read_source_with_stdin(&[path.display().to_string()], Cursor::new(Vec::new()))
        .expect_err("oversized file must fail closed");

    assert_eq!(error.status, faber_cli::exit_status::DATA_ERROR);
}

#[test]
fn missing_file_is_an_unreadable_input() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("missing.fab");

    let error = read_source_with_stdin(&[path.display().to_string()], Cursor::new(Vec::new()))
        .expect_err("a missing file cannot be read");

    assert_eq!(error.status, faber_cli::exit_status::NO_INPUT);
}

#[test]
fn non_utf8_input_is_a_data_error() {
    let input = Cursor::new(vec![0xff, 0xfe]);

    let error = read_utf8_with_limit(input, "test source", 5).expect_err("not UTF-8");

    assert_eq!(error.status, faber_cli::exit_status::DATA_ERROR);
}

#[test]
fn file_source_respects_custom_limit_equality_and_overflow() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("bounded.fab");
    std::fs::write(&path, "abcde").expect("write source");

    let exact = read_source_file_with_limit(&path, 5).expect("exact limit is accepted");
    assert_eq!(exact, "abcde");

    let error = read_source_file_with_limit(&path, 4).expect_err("fifth byte exceeds limit");
    assert_eq!(error.status, faber_cli::exit_status::DATA_ERROR);
}
