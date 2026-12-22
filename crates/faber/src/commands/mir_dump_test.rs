//! `faber mir` reads a file in the product reader locale, as `check`, `build`
//! and `run` do (it used to read plain source as Latin and fail to parse).

use std::process::Command;

fn run_mir(args: &[&str]) -> (bool, String, String) {
    let binary = super::format_test::faber_binary()
        .canonicalize()
        .expect("locate faber binary");
    let output = Command::new(binary)
        .args(["debug", "mir"])
        .args(args)
        .output()
        .expect("run faber debug mir");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn mir_reads_plain_english_source_without_frontmatter() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("plain.fab");
    std::fs::write(&file, "fn f() → signed { return 3 }\n").expect("write source");
    let path = file.to_str().expect("utf-8 path");
    let (ok, stdout, stderr) = run_mir(&[path]);
    assert!(ok, "plain en source must parse:\n{stderr}");
    assert!(
        stdout.starts_with("+++ sexp mir\n(mir"),
        "MIR text on stdout:\n{stdout}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn mir_keeps_a_files_own_frontmatter_locale() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("latin.fab");
    std::fs::write(
        &file,
        "+++\nlocale = \"la\"\n+++\nfunctio f() → signatus { redde 3 }\n",
    )
    .expect("write source");
    let path = file.to_str().expect("utf-8 path");
    let (ok, stdout, stderr) = run_mir(&[path]);
    assert!(ok, "a la file with frontmatter must parse:\n{stderr}");
    assert!(
        stdout.starts_with("+++ sexp mir\n(mir"),
        "MIR text on stdout:\n{stdout}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn mir_reads_plain_english_source_on_stdin() {
    use std::io::Write;
    let binary = super::format_test::faber_binary()
        .canonicalize()
        .expect("locate faber binary");
    let mut child = Command::new(binary)
        .args(["debug", "mir", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn faber debug mir -");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(b"fn f() \xe2\x86\x92 int { return 3 }\n")
        .expect("write stdin");
    let output = child.wait_with_output().expect("wait for faber mir");
    assert!(
        output.status.success(),
        "stdin en source must parse:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(feature = "run")]
#[test]
fn source_policy_mir_config_preserves_default_and_explicit_home() {
    let default = super::mir_dump_config(&[], None);
    let explicit = std::path::Path::new("relative-home");
    let overridden = super::mir_dump_config(&[], Some(explicit));
    assert_eq!(
        overridden.library_home,
        Some(faber_cli::package::absolutize_path(explicit))
    );
    assert_eq!(
        default.library_home,
        super::single_file_locale_config(&[]).library_home
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo and faber; run with scripta/toolchain-tests"]
fn mir_emit_stdout_and_file_round_trip() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source.fab");
    let file = root.path().join("output.fab");
    std::fs::write(&source, "fn f() → signed { return 3 }\n").unwrap();
    let binary = super::format_test::faber_binary().canonicalize().unwrap();
    let stdout = Command::new(&binary)
        .args(["emit", "--target", "mir"])
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        stdout.status.success(),
        "{}",
        String::from_utf8_lossy(&stdout.stderr)
    );
    let written = Command::new(&binary)
        .args(["emit", "--target", "mir", "-o"])
        .arg(&file)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        written.status.success(),
        "{}",
        String::from_utf8_lossy(&written.stderr)
    );
    assert!(written.stdout.is_empty());
    let text = String::from_utf8(stdout.stdout).unwrap();
    assert_eq!(text, std::fs::read_to_string(file).unwrap());
    let debug = Command::new(binary)
        .args(["debug", "mir"])
        .arg(&source)
        .output()
        .unwrap();
    assert!(debug.status.success());
    assert_eq!(text.as_bytes(), debug.stdout);
    let sections = radix::module::driver::split_frontmatter(&text).unwrap();
    assert!(sections.is_ir_only());
    let document = sections.mir_section().unwrap().content;
    let program = radix_mir::sexp::serde_codec::decode_document(document).unwrap();
    assert_eq!(
        radix_mir::sexp::serde_codec::encode_document(&program)
            .unwrap()
            .trim(),
        document.trim()
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo and faber; run with scripta/toolchain-tests"]
fn corpus_emit_refuses_mir_document_target() {
    let binary = super::format_test::faber_binary().canonicalize().unwrap();
    let output = Command::new(binary)
        .args(["corpus", "emit", "verbum-01", "--target", "mir"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("use `faber emit --target mir`"));
}
