#![cfg(all(feature = "run", feature = "mir-clif"))]

//! End-to-end CLI tests for `faber shell` and the `fsh -> faber` multi-call symlink.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn faber_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_faber"))
}

#[cfg(unix)]
fn create_fsh_symlink(dir: &std::path::Path) -> PathBuf {
    let link = dir.join("fsh");
    std::os::unix::fs::symlink(faber_bin(), &link).expect("create fsh symlink");
    link
}

fn run_with_stdin(program: &std::path::Path, args: &[&str], stdin_data: &str) -> Output {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn process");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(stdin_data.as_bytes())
            .expect("write stdin payload");
    }
    child.wait_with_output().expect("wait for process")
}

#[test]
fn faber_shell_inline_command_eval_and_stdin_have_clean_stderr() {
    let bin = faber_bin();

    // -c wraps statements in English `main { ... }`
    let out = Command::new(&bin)
        .args(["shell", "-c", "print \"hello-c\""])
        .output()
        .expect("run faber shell -c");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hello-c\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // -l la -c wraps statements in Latin `incipit { ... }`
    let out = Command::new(&bin)
        .args(["shell", "-l", "la", "-c", "scribe \"salve\""])
        .output()
        .expect("run faber shell -l la -c");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "salve\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // -l zh-Hans -c wraps statements in Chinese `入口 { ... }`
    let out = Command::new(&bin)
        .args(["shell", "-l", "zh-Hans", "-c", "写入 \"你好\""])
        .output()
        .expect("run faber shell -l zh-Hans -c");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "你好\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // -c - reads statements from stdin and wraps
    let out = run_with_stdin(&bin, &["shell", "-c", "-"], "print \"stdin-wrap\"\n");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "stdin-wrap\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // -e - reads raw program from stdin
    let out = run_with_stdin(
        &bin,
        &["shell", "-e", "-"],
        "main {\n    print \"stdin-raw\"\n}\n",
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "stdin-raw\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // bare piped stdin (no source selector) runs raw stdin
    let out = run_with_stdin(
        &bin,
        &["shell"],
        "main {\n    print \"implicit-stdin\"\n}\n",
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "implicit-stdin\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // -e with norma:process and trailing flags passed verbatim without `--`
    let out = Command::new(&bin)
        .args([
            "shell",
            "-e",
            "import from \"norma:process\"\nmain {\n    let list<string> argv ← process.argv()\n    for from argv let a {\n        print a\n    }\n}\n",
            "--help",
            "-l",
            "la",
            "value",
        ])
        .output()
        .expect("run faber shell -e with trailing flags");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "--help\n-l\nla\nvalue\n"
    );
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");
}

#[cfg(unix)]
#[test]
fn fsh_symlink_executes_extensionless_shebang_script_with_imports_and_tests() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().expect("temp dir");
    let bin_dir = temp.path().join("bin");
    let scripts_dir = temp.path().join("scripts");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    fs::create_dir_all(&scripts_dir).expect("scripts dir");

    let fsh = create_fsh_symlink(&bin_dir);

    // Help reports `fsh` program name when invoked via symlink.
    let help = Command::new(&fsh)
        .arg("--help")
        .output()
        .expect("fsh --help");
    assert!(help.status.success(), "{help:?}");
    assert!(String::from_utf8_lossy(&help.stdout).contains("fsh [OPTIONS] <SCRIPT> [ARGS...]"));

    // Sibling helper module in the script directory.
    fs::write(
        scripts_dir.join("helper.fab"),
        "@ public\nfn greet(string who) → string {\n    return \"hi:\" + who\n}\n",
    )
    .expect("write helper");

    // Extensionless executable script with shebang, `+++ toml`, `norma:process`, sibling import,
    // and co-located `+++ faber test`.
    let script = scripts_dir.join("demo-tool");
    let script_source = "\
#!/usr/bin/env fsh
+++ toml
locale = \"en\"

+++ faber
import from \"norma:process\"
import from \"./helper\"

main {
    let list<string> argv ← process.argv()
    print format_greeting(argv[0])
    print argv[1]
}

@ public
fn format_greeting(string who) → string {
    return helper.greet(who)
}

+++ faber test
test \"local function calling imported helper\" {
    assert format_greeting(\"world\") ≡ \"hi:world\"
}
";
    fs::write(&script, script_source).expect("write script");
    let mut perms = fs::metadata(&script).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script, perms).expect("chmod +x");

    // 1. Direct execution via OS shebang (`#!/usr/bin/env fsh`) with our temp bin_dir on PATH.
    let existing_path = std::env::var_os("PATH").unwrap_or_default();
    let mut path_entries = vec![bin_dir.clone()];
    path_entries.extend(std::env::split_paths(&existing_path));
    let joined_path = std::env::join_paths(path_entries).expect("join PATH");

    let out = Command::new(&script)
        .args(["--help", "--flag"])
        .env("PATH", &joined_path)
        .output()
        .expect("exec shebang script");
    assert!(
        out.status.success(),
        "shebang run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hi:--help\n--flag\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // 2. Co-located `+++ faber test` passes via `faber test` on the extensionless shebang script.
    let test_out = Command::new(faber_bin())
        .args(["test", &script.display().to_string()])
        .output()
        .expect("faber test on extensionless shebang script");
    assert!(
        test_out.status.success(),
        "faber test failed: stdout={} stderr={}",
        String::from_utf8_lossy(&test_out.stdout),
        String::from_utf8_lossy(&test_out.stderr)
    );
}

#[cfg(all(unix, feature = "hir-faber"))]
#[test]
fn faber_format_preserves_shebang_on_line_one() {
    let temp = tempfile::tempdir().expect("temp dir");
    let file = temp.path().join("shebang.fab");
    let source = "\
#!/usr/bin/env fsh
+++ toml
locale = \"en\"

+++ faber
main {
print \"hi\"
}
";
    fs::write(&file, source).expect("write shebang.fab");

    let out = Command::new(faber_bin())
        .args(["format", "--stdout", &file.display().to_string()])
        .output()
        .expect("faber format --stdout");
    assert!(
        out.status.success(),
        "format failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let formatted = String::from_utf8_lossy(&out.stdout);
    assert!(
        formatted.starts_with("#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ faber\n"),
        "unexpected formatted output:\n{formatted}"
    );
    assert!(formatted.contains("    print \"hi\""));
}

#[test]
fn inline_and_stdin_resolve_relative_imports_from_working_directory_without_leaking_temp_files() {
    let temp = tempfile::tempdir().expect("temp dir");
    fs::write(
        temp.path().join("helper.fab"),
        "@ public\nfn tag(string name) → string {\n    return \"cwd:\" + name\n}\n",
    )
    .expect("write helper.fab");

    let bin = faber_bin();

    // 1. `-e` resolves `./helper` relative to CWD.
    let out = Command::new(&bin)
        .current_dir(temp.path())
        .args([
            "shell",
            "-e",
            "import from \"./helper\"\nmain {\n    print helper.tag(\"eval\")\n}\n",
        ])
        .output()
        .expect("run faber shell -e with CWD relative import");
    assert!(
        out.status.success(),
        "eval CWD import failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "cwd:eval\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // 2. `-e -` resolves `./helper` relative to CWD.
    let mut child = Command::new(&bin)
        .current_dir(temp.path())
        .args(["shell", "-e", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber shell -e -");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(
                b"import from \"./helper\"\nmain {\n    print helper.tag(\"stdin-eval\")\n}\n",
            )
            .expect("write stdin");
    }
    let out = child.wait_with_output().expect("wait -e -");
    assert!(
        out.status.success(),
        "-e - CWD import failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "cwd:stdin-eval\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // 3. `-` resolves `./helper` relative to CWD.
    let mut child = Command::new(&bin)
        .current_dir(temp.path())
        .args(["shell", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber shell -");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(b"import from \"./helper\"\nmain {\n    print helper.tag(\"dash\")\n}\n")
            .expect("write stdin");
    }
    let out = child.wait_with_output().expect("wait -");
    assert!(
        out.status.success(),
        "- CWD import failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "cwd:dash\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // 4. Nothing is written to CWD (clean directory before and after execution).
    let entries: Vec<String> = fs::read_dir(temp.path())
        .expect("read_dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["helper.fab".to_owned()]);
}

#[cfg(unix)]
#[test]
fn inline_and_stdin_resolve_relative_imports_in_read_only_working_directory() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().expect("temp dir");
    let ro_dir = temp.path().join("readonly");
    fs::create_dir_all(&ro_dir).expect("create readonly dir");
    fs::write(
        ro_dir.join("helper.fab"),
        "@ public\nfn tag(string name) → string {\n    return \"ro:\" + name\n}\n",
    )
    .expect("write helper.fab");

    // Lock the working directory read-only so staging cannot write inside it.
    let mut perms = fs::metadata(&ro_dir).expect("metadata").permissions();
    perms.set_mode(0o555);
    fs::set_permissions(&ro_dir, perms).expect("chmod 0555");

    let bin = faber_bin();
    let eval_out = Command::new(&bin)
        .current_dir(&ro_dir)
        .args([
            "shell",
            "-e",
            "import from \"./helper\"\nmain {\n    print helper.tag(\"eval\")\n}\n",
        ])
        .output()
        .expect("run faber shell -e in read-only CWD");

    let mut child = Command::new(&bin)
        .current_dir(&ro_dir)
        .args(["shell", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber shell - in read-only CWD");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(b"import from \"./helper\"\nmain {\n    print helper.tag(\"stdin\")\n}\n")
            .expect("write stdin");
    }
    let stdin_out = child.wait_with_output().expect("wait - in read-only CWD");

    // Restore write permission before assertions so tempfile cleanup always succeeds.
    let mut restore = fs::metadata(&ro_dir).expect("metadata").permissions();
    restore.set_mode(0o755);
    fs::set_permissions(&ro_dir, restore).expect("chmod 0755");

    assert!(
        eval_out.status.success(),
        "read-only CWD -e failed: stdout={} stderr={}",
        String::from_utf8_lossy(&eval_out.stdout),
        String::from_utf8_lossy(&eval_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&eval_out.stdout), "ro:eval\n");
    assert_eq!(String::from_utf8_lossy(&eval_out.stderr), "");

    assert!(
        stdin_out.status.success(),
        "read-only CWD - failed: stdout={} stderr={}",
        String::from_utf8_lossy(&stdin_out.stdout),
        String::from_utf8_lossy(&stdin_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&stdin_out.stdout), "ro:stdin\n");
    assert_eq!(String::from_utf8_lossy(&stdin_out.stderr), "");
}
