#![cfg(feature = "device")]
//! End-to-end CLI tests for `faber emit --target air` and `--cache`.

use std::fs;
use std::process::{Command, Output, Stdio};

fn run_faber(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber binary")
}

fn air_fixture() -> &'static str {
    concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "@ faber { lane = \"air\" }\n",
        "fn scale_sum(tf32[2] x) → f32 {\n",
        "    return (x + x).sum()\n",
        "}\n",
        "\n",
        "main {\n",
        "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n",
        "    let _ out ← scale_sum(x)\n",
        "}\n",
    )
}

#[test]
fn portable_air_emit_stdout_and_output_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    let out_file = dir.path().join("out").join("main.air.fab");
    fs::write(&entry, air_fixture()).expect("write entry");
    let entry_arg = entry.to_str().expect("utf-8");

    let stdout_run = run_faber(&["emit", "--target", "air", entry_arg]);
    assert!(
        stdout_run.status.success(),
        "emit --target air failed:\n{}",
        String::from_utf8_lossy(&stdout_run.stderr)
    );
    let stdout = String::from_utf8(stdout_run.stdout).expect("utf-8");
    assert!(stdout.starts_with("+++ sexp air\n"), "{stdout}");
    assert!(stdout.contains("(schema 1)"), "{stdout}");
    assert!(stdout.contains("scale_sum"), "{stdout}");

    let file_run = run_faber(&[
        "emit",
        "--target",
        "air",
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
fn portable_air_cache_append_replace_preserve_and_refusals() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("dual.fab");
    let original = concat!(
        "+++ toml\r\n",
        "# preserve metadata comment\r\n",
        "locale = \"en\"\r\n",
        "\r\n",
        "+++ faber\r\n",
        "@ faber { lane = \"air\" }\r\n",
        "fn scale_sum(tf32[2] x) → f32 {\r\n",
        "    return (x + x).sum()\r\n",
        "}\r\n",
        "\r\n",
        "main {\r\n",
        "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\r\n",
        "    let _ out ← scale_sum(x)\r\n",
        "}\r\n",
        "\r\n",
        "+++ faber test\r\n",
        "test \"keep me\" {\r\n",
        "    assert 1 ≡ 1\r\n",
        "}\r\n",
    );
    fs::write(&file, original).expect("write");
    let file_arg = file.to_str().expect("utf-8");

    let first = run_faber(&["emit", "--target", "air", "--cache", file_arg]);
    assert!(
        first.status.success(),
        "first --cache failed:\n{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(first.stdout.is_empty());
    let after_first = fs::read_to_string(&file).expect("read");
    assert!(
        after_first.starts_with(original),
        "non-AIR sections must be preserved"
    );
    let split_first = radix::module::driver::split_frontmatter(&after_first).expect("split");
    let air_first = split_first.air_section().expect("air section");
    let first_stamp = air_first.digest.expect("stamp").to_owned();
    assert!(air_first.content.contains("(schema 1)"));

    let second = run_faber(&["emit", "--target", "air", "--cache", file_arg]);
    assert!(second.status.success());
    assert_eq!(
        fs::read_to_string(&file).expect("read second"),
        after_first,
        "idempotent"
    );

    let edited = after_first.replace("scale_sum", "scale_sum2");
    fs::write(&file, &edited).expect("edit");
    let replaced = run_faber(&["emit", "--target", "air", "--cache", file_arg]);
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
            .filter(|s| s.kind == radix::module::driver::SexpIrKind::Air)
            .count(),
        1
    );
    let air_replace = split_replace.air_section().expect("air");
    assert_ne!(
        air_replace.digest.expect("updated stamp"),
        first_stamp.as_str()
    );
    assert!(after_replace.contains("# preserve metadata comment\r\n"));
    assert!(after_replace.contains("test \"keep me\""));

    let with_output = run_faber(&[
        "emit",
        "--target",
        "air",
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
        stderr.contains("hir") && stderr.contains("air"),
        "wrong-target message should name hir and air: {stderr}"
    );
}
