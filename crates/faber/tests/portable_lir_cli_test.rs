#![cfg(feature = "lir")]
//! End-to-end CLI tests for `faber emit --target lir`, `--cache`, and `faber format`.

use std::fs;
use std::process::{Command, Output, Stdio};

fn run_faber(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber binary")
}

fn lir_fixture() -> &'static str {
    concat!(
        "+++ toml\n",
        "locale = \"la\"\n",
        "\n",
        "+++ faber\n",
        "functio saluta() {}\n",
    )
}

fn assert_target_free_lir(stdout: &str) {
    use radix_sexp::sexp::{self, Sexp};

    let payload = stdout
        .strip_prefix("+++ sexp lir\n")
        .expect("standalone LIR header");
    let root = sexp::parse(payload).expect("parse LIR payload");
    let Sexp::List(fields) = root else {
        panic!("LIR root must be a list");
    };
    assert!(
        !fields.iter().any(|field| matches!(field, Sexp::List(items)
            if matches!(items.first(), Some(Sexp::Symbol(name)) if name == "target"))),
        "LIR root must not contain a target field"
    );
    let program = radix_lir::sexp::decode(payload).expect("decode LIR payload");
    radix_lir::validate(&program).expect("validate LIR payload");
    assert!(
        !program.functions.is_empty(),
        "fixture must produce a function"
    );
}

#[test]
fn portable_lir_emit_stdout_and_output_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    let out_file = dir.path().join("out").join("main.lir.fab");
    fs::write(&entry, lir_fixture()).expect("write entry");
    let entry_arg = entry.to_str().expect("utf-8");

    let stdout_run = run_faber(&["emit", "--target", "lir", entry_arg]);
    assert!(
        stdout_run.status.success(),
        "emit --target lir failed:\n{}",
        String::from_utf8_lossy(&stdout_run.stderr)
    );
    let stdout = String::from_utf8(stdout_run.stdout).expect("utf-8");
    assert!(stdout.starts_with("+++ sexp lir\n"), "{stdout}");
    assert!(stdout.contains("(schema 1)"), "{stdout}");
    assert_target_free_lir(&stdout);

    let legacy = stdout.replacen("(schema 1)", "(schema 1) (target clif-host)", 1);
    assert!(std::panic::catch_unwind(|| assert_target_free_lir(&legacy)).is_err());
    let mut empty = radix_lir::sexp::decode(stdout.strip_prefix("+++ sexp lir\n").unwrap())
        .expect("decode emitted LIR");
    empty.functions.clear();
    empty.entries.clear();
    radix_lir::validate(&empty).expect("empty program is otherwise valid");
    let empty = radix_lir::sexp::format_section(&empty);
    assert!(std::panic::catch_unwind(|| assert_target_free_lir(&empty)).is_err());

    let file_run = run_faber(&[
        "emit",
        "--target",
        "lir",
        entry_arg,
        "-o",
        out_file.to_str().expect("utf-8"),
    ]);
    assert!(
        file_run.status.success(),
        "emit -o failed:\n{}",
        String::from_utf8_lossy(&file_run.stderr)
    );
    assert!(file_run.stdout.is_empty());
    let written = fs::read_to_string(&out_file).expect("read out");
    assert_eq!(written, stdout);
}

#[test]
fn portable_lir_cache_append_replace_preserve_format_and_refusals() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("dual.fab");
    let lean_hex = "b".repeat(64);
    let original = format!(
        "+++ toml\r\n\
         # preserve metadata comment\r\n\
         locale = \"la\"\r\n\
         \r\n\
         +++ faber\r\n\
         functio saluta() {{\r\n\
         }}\r\n\
         \r\n\
         +++ lean model sha256:{lean_hex}\r\n\
         def saluta : Unit := ()\r\n\
         \r\n\
         +++ lean proof\r\n\
         theorem ok : True := by trivial\r\n"
    );
    fs::write(&file, &original).expect("write");
    let file_arg = file.to_str().expect("utf-8");

    let first = run_faber(&["emit", "--target", "lir", "--cache", file_arg]);
    assert!(
        first.status.success(),
        "first --cache failed:\n{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(first.stdout.is_empty());
    let after_first = fs::read_to_string(&file).expect("read");
    let split_first = radix::module::driver::split_frontmatter(&after_first).expect("split");
    let lir_first = split_first.lir_section().expect("lir section");
    let first_stamp = lir_first.digest.expect("stamp").to_owned();
    assert!(lir_first.content.contains("(schema 1)"));
    assert!(
        lir_first.byte_offset
            < split_first
                .lean_model_section()
                .expect("lean model")
                .byte_offset
    );

    // Second --cache on a fresh section leaves the file byte-identical.
    let second = run_faber(&["emit", "--target", "lir", "--cache", file_arg]);
    assert!(second.status.success());
    assert_eq!(
        fs::read_to_string(&file).expect("read second"),
        after_first,
        "fresh section must stay byte-identical"
    );

    // `faber format --stdout` keeps the stamped LIR section ahead of lean/proof.
    let fmt = run_faber(&["format", "--stdout", file_arg]);
    assert!(
        fmt.status.success(),
        "faber format failed:\n{}",
        String::from_utf8_lossy(&fmt.stderr)
    );
    let formatted = String::from_utf8(fmt.stdout).expect("utf-8");
    let split_fmt = radix::module::driver::split_frontmatter(&formatted).expect("split fmt");
    let lir_fmt = split_fmt.lir_section().expect("format keeps lir");
    assert_eq!(lir_fmt.digest, Some(first_stamp.as_str()));
    assert!(
        lir_fmt.byte_offset
            < split_fmt
                .lean_model_section()
                .expect("lean model")
                .byte_offset
    );
    assert!(
        split_fmt
            .lean_model_section()
            .expect("lean model")
            .byte_offset
            < split_fmt
                .lean_proof_section()
                .expect("lean proof")
                .byte_offset
    );

    // Editing the authored body makes the LIR section stale; `--cache` drops and re-emits it.
    let edited = after_first.replace("saluta", "saluta2");
    fs::write(&file, &edited).expect("edit");
    let replaced = run_faber(&["emit", "--target", "lir", "--cache", file_arg]);
    assert!(
        replaced.status.success(),
        "replace failed:\n{}",
        String::from_utf8_lossy(&replaced.stderr)
    );
    let after_replace = fs::read_to_string(&file).expect("read replace");
    let split_replace = radix::module::driver::split_frontmatter(&after_replace).expect("split");
    assert_eq!(
        split_replace
            .ir_sections()
            .into_iter()
            .filter(|s| s.kind == radix::module::driver::SexpIrKind::Lir)
            .count(),
        1
    );
    let lir_replace = split_replace.lir_section().expect("lir");
    assert_ne!(
        lir_replace.digest.expect("updated stamp"),
        first_stamp.as_str()
    );
    assert!(after_replace.contains("# preserve metadata comment\r\n"));
    assert!(after_replace.contains("theorem ok : True := by trivial"));

    // Usage refusals.
    let with_output = run_faber(&[
        "emit",
        "--target",
        "lir",
        "--cache",
        file_arg,
        "-o",
        dir.path().join("out.fab").to_str().expect("utf-8"),
    ]);
    assert!(!with_output.status.success());

    let wrong = run_faber(&["emit", "--target", "mir", "--cache", file_arg]);
    assert!(!wrong.status.success());
    let stderr = String::from_utf8_lossy(&wrong.stderr);
    assert!(
        stderr.contains("hir") && stderr.contains("air") && stderr.contains("lir"),
        "wrong-target message should name hir, air, and lir: {stderr}"
    );
}

#[test]
fn portable_lir_emit_reuses_fresh_section_without_relowering() {
    let dir = tempfile::tempdir().expect("tempdir");
    let seed = dir.path().join("seed.fab");
    fs::write(&seed, lir_fixture()).expect("write seed");
    let seed_run = run_faber(&["emit", "--target", "lir", seed.to_str().expect("utf-8")]);
    assert!(
        seed_run.status.success(),
        "seed emit failed:\n{}",
        String::from_utf8_lossy(&seed_run.stderr)
    );
    let seed_doc = String::from_utf8(seed_run.stdout).expect("utf-8");
    let seed_payload = seed_doc
        .strip_prefix("+++ sexp lir\n")
        .expect("standalone LIR header");

    // This body passes analysis cleanly, while MIR→LIR lowering refuses `set<int>`.
    // Stamping a valid target-free LIR section onto it proves `emit --target lir`
    // consumes the fresh section without re-lowering.
    let bypass_source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn keep(set<signed> items) → set<signed> {\n    return items\n}\n";
    let split = radix::module::driver::split_frontmatter(bypass_source).expect("split");
    let stamp = radix::services::portable_lir_freshness_stamp(split.body, &[]);
    let stamped =
        radix::module::driver::splice_lir_section(bypass_source, Some(&stamp), seed_payload)
            .expect("splice");
    let bypass_file = dir.path().join("bypass.fab");
    fs::write(&bypass_file, &stamped).expect("write bypass");

    let fresh_run = run_faber(&[
        "emit",
        "--target",
        "lir",
        bypass_file.to_str().expect("utf-8"),
    ]);
    assert!(
        fresh_run.status.success(),
        "emit on fresh LIR section must not re-lower:\n{}",
        String::from_utf8_lossy(&fresh_run.stderr)
    );
    assert_eq!(
        String::from_utf8(fresh_run.stdout).expect("utf-8"),
        seed_doc
    );

    // Editing the body invalidates the stamp and falls back to lowering, which refuses `set<int>`.
    fs::write(
        &bypass_file,
        stamped.replace("return items", "return items "),
    )
    .expect("edit");
    let stale_run = run_faber(&[
        "emit",
        "--target",
        "lir",
        bypass_file.to_str().expect("utf-8"),
    ]);
    assert!(
        !stale_run.status.success(),
        "stale section must re-lower and fail"
    );
}

#[test]
fn portable_lir_cache_respects_source_byte_limit_cli() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Oversized sparse file above MAX_PACKAGE_SOURCE_BYTES is refused without modifying the file.
    let oversized = dir.path().join("oversized.fab");
    let oversized_len = radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES + 1;
    let file = fs::File::create(&oversized).expect("create sparse file");
    file.set_len(oversized_len).expect("size sparse file");
    drop(file);

    let refused = run_faber(&[
        "emit",
        "--target",
        "lir",
        "--cache",
        oversized.to_str().expect("utf-8"),
    ]);
    assert_eq!(
        refused.status.code(),
        Some(faber_cli::exit_status::DATA_ERROR),
        "oversized cache refresh must exit DATA_ERROR:\n{}",
        String::from_utf8_lossy(&refused.stderr)
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains(&radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES.to_string()),
        "stderr should cite MAX_PACKAGE_SOURCE_BYTES: {stderr}"
    );
    assert_eq!(
        fs::metadata(&oversized).expect("metadata").len(),
        oversized_len,
        "oversized file must remain untouched"
    );

    // Legal file refreshes cleanly and can be read back by standalone `emit --target lir`.
    let legal = dir.path().join("legal.fab");
    fs::write(&legal, lir_fixture()).expect("write legal fixture");
    let legal_arg = legal.to_str().expect("utf-8");

    let refreshed = run_faber(&["emit", "--target", "lir", "--cache", legal_arg]);
    assert!(
        refreshed.status.success(),
        "legal cache refresh failed:\n{}",
        String::from_utf8_lossy(&refreshed.stderr)
    );
    let standalone = run_faber(&["emit", "--target", "lir", legal_arg]);
    assert!(
        standalone.status.success(),
        "standalone emit failed to read back refreshed file:\n{}",
        String::from_utf8_lossy(&standalone.stderr)
    );
    let stdout = String::from_utf8(standalone.stdout).expect("utf-8");
    assert!(stdout.starts_with("+++ sexp lir\n"), "{stdout}");
    assert!(stdout.contains("(schema 1)"), "{stdout}");
}
