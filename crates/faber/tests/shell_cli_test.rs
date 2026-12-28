#![cfg(all(feature = "run", feature = "mir-clif"))]

//! End-to-end CLI tests for `faber shell` and the `fsh -> faber` multi-call symlink.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn faber_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_faber-bare"))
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
fn shell_script_symlink_resolves_imports_from_target_directory() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().expect("temp dir");
    let scripts = temp.path().join("scripts");
    let bin = temp.path().join("bin");
    fs::create_dir(&scripts).expect("scripts dir");
    fs::create_dir(&bin).expect("bin dir");
    fs::write(
        scripts.join("helper.fab"),
        "@ public\nfn greeting() → string {\n    return \"target\"\n}\n",
    )
    .expect("write helper");
    // A decoy makes a wrong import base observable even if compilation succeeds.
    fs::write(
        bin.join("helper.fab"),
        "@ public\nfn greeting() → string {\n    return \"link\"\n}\n",
    )
    .expect("write decoy");
    let script = scripts.join("app.fab");
    fs::write(
        &script,
        "#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\"\nmain {\n    print helper.greeting()\n}\n",
    )
    .expect("write script");
    let link = bin.join("app");
    symlink("../scripts/app.fab", &link).expect("link script");
    let chained_link = bin.join("chained");
    symlink("app", &chained_link).expect("chain script link");
    let fsh = create_fsh_symlink(&bin);

    for (program, shell_arg, path) in [
        (faber_bin(), true, &script),
        (faber_bin(), true, &link),
        (fsh, false, &chained_link),
    ] {
        let mut command = Command::new(program);
        if shell_arg {
            command.arg("shell");
        }
        let output = command.arg(path).output().expect("run script");
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"target\n");
        assert!(output.stderr.is_empty(), "{output:?}");
    }
}

#[cfg(unix)]
#[test]
fn shell_script_symlink_uses_target_side_library_home() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().expect("temp dir");
    for (project, marker) in [
        ("target", "target"),
        ("link", "link"),
        ("override", "override"),
    ] {
        let root = temp.path().join(project);
        let provider = root.join("libs/gradus");
        fs::create_dir_all(provider.join("src")).expect("provider dir");
        fs::write(
            provider.join("faber.toml"),
            "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
        )
        .expect("provider manifest");
        fs::write(
            provider.join("src/gradient.fab"),
            format!("+++\nlocale = \"en\"\n+++\n\n@ public\nfn marker() → string {{\n    return \"{marker}\"\n}}\n"),
        )
        .expect("provider module");
        fs::write(
            root.join("faber.toml"),
            "[package]\nname = \"consumer\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"libs\"\n",
        )
        .expect("consumer manifest");
    }
    let target = temp.path().join("target/src/main.fab");
    fs::create_dir_all(target.parent().unwrap()).expect("source dir");
    fs::write(
        &target,
        "+++\nlocale = \"en\"\n+++\n\nimport from \"gradus:gradient\" let gradient\nmain {\n    print gradient.marker()\n}\n",
    )
    .expect("script");
    let link = temp.path().join("link/app.fab");
    symlink(&target, &link).expect("script link");

    for (path, flag, expected) in [
        (&target, false, b"target\n".as_slice()),
        (&link, false, b"target\n".as_slice()),
        (&link, true, b"override\n".as_slice()),
    ] {
        let mut command = Command::new(faber_bin());
        command.arg("shell");
        if flag {
            command
                .arg("--library-home")
                .arg(temp.path().join("override/libs"));
        }
        let output = command.arg(path).output().expect("run script");
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, expected);
        assert!(output.stderr.is_empty(), "{output:?}");
    }
}

#[cfg(unix)]
#[test]
fn shell_script_parent_follows_symlink_before_resolution() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().expect("temp dir");
    let cwd = temp.path().join("cwd");
    let target = temp.path().join("target");
    let bin = temp.path().join("bin");
    fs::create_dir(&cwd).expect("cwd");
    fs::create_dir(&bin).expect("bin dir");
    fs::create_dir_all(target.join("sub")).expect("target subdir");
    fs::write(target.join("app.fab"), "main {\n    print \"target\"\n}\n").expect("target script");
    symlink("../target/sub", cwd.join("link")).expect("directory symlink");
    let fsh = create_fsh_symlink(&bin);

    // A decoy at the lexically normalized location makes a wrong resolution observable.
    let decoy = cwd.join("app.fab");
    fs::write(&decoy, "main {\n    print \"decoy\"\n}\n").expect("decoy script");
    let relative = PathBuf::from("link/../app.fab");
    let absolute = cwd.join(&relative);
    let faber = faber_bin();

    // Every route that supplies a script path resolves it against the filesystem: the positional
    // argument, the `--` selector, the `fsh` multi-call, and an absolute spelling.
    let routes: [(&str, &std::path::Path, bool, bool, &std::path::Path); 4] = [
        ("positional", &faber, true, false, &relative),
        ("double dash", &faber, true, true, &relative),
        ("fsh", &fsh, false, false, &relative),
        ("absolute", &faber, true, false, &absolute),
    ];
    for (route, program, shell_arg, selector, path) in routes {
        let mut command = Command::new(program);
        command.current_dir(&cwd);
        if shell_arg {
            command.arg("shell");
        }
        if selector {
            command.arg("--");
        }
        let output = command.arg(path).output().expect("run script");
        assert!(output.status.success(), "{route}: {output:?}");
        assert_eq!(output.stdout, b"target\n", "{route}");
        assert!(output.stderr.is_empty(), "{route}: {output:?}");
    }

    // The same path with no lexical alternative still resolves through the symlink.
    fs::remove_file(&decoy).expect("remove decoy");
    let output = Command::new(&faber)
        .current_dir(&cwd)
        .args(["shell", "link/../app.fab"])
        .output()
        .expect("run script");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"target\n");
    assert!(output.stderr.is_empty(), "{output:?}");
}

#[cfg(unix)]
#[test]
fn shell_script_parent_does_not_hide_missing_component() {
    let temp = tempfile::tempdir().expect("temp dir");
    fs::write(
        temp.path().join("app.fab"),
        "main {\n    print \"decoy\"\n}\n",
    )
    .expect("decoy script");
    let path = temp.path().join("missing/../app.fab");
    for selector in [false, true] {
        let mut command = Command::new(faber_bin());
        command.arg("shell");
        if selector {
            command.arg("--");
        }
        let output = command.arg(&path).output().expect("run script");
        assert!(!output.status.success(), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("cannot resolve script path"), "{stderr}");
        assert!(stderr.contains(&*path.display().to_string()), "{stderr}");
    }
}

#[cfg(unix)]
#[test]
fn shell_rejects_unresolvable_script_symlinks() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().expect("temp dir");
    let broken = temp.path().join("broken");
    let cyclic = temp.path().join("cyclic");
    symlink("missing", &broken).expect("broken link");
    symlink("cyclic", &cyclic).expect("cyclic link");
    let fsh = create_fsh_symlink(temp.path());

    for (program, shell_arg, path) in [(faber_bin(), true, &broken), (fsh, false, &cyclic)] {
        let mut command = Command::new(program);
        if shell_arg {
            command.arg("shell");
        }
        let output = command.arg(path).output().expect("run script");
        assert!(!output.status.success(), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("cannot resolve script path"), "{stderr}");
        assert!(stderr.contains(&*path.display().to_string()), "{stderr}");
    }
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
fn inline_command_accepts_top_level_imports_like_a_file() {
    let bin = faber_bin();

    // A `-c` snippet with a top-level `norma:*` import resolves it exactly like the same
    // statements in a `.fab` file: the import stays a module item above the wrapped entry block.
    let out = Command::new(&bin)
        .args([
            "shell",
            "-c",
            "import from \"norma:console\"\nconsole.print(\"hello-c\")",
        ])
        .output()
        .expect("run faber shell -c with top-level import");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hello-c\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // `-c -` (stdin statements) hoists the same way.
    let out = run_with_stdin(
        &bin,
        &["shell", "-c", "-"],
        "import from \"norma:console\"\nconsole.print(\"stdin-c\")\n",
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "stdin-c\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // A complete program (import plus entry block) pasted into `-c` runs like the file does.
    let out = Command::new(&bin)
        .args([
            "shell",
            "-c",
            "import from \"norma:console\"\nmain {\n    console.print(\"hello-main\")\n}",
        ])
        .output()
        .expect("run faber shell -c with complete program");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hello-main\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // Single-quoted ASCII literals containing `{` do not raise brace depth and block hoisting
    // of a following top-level import on either `-c` or `-c -`.
    let ascii_brace_snippet = "console.print('{')\nimport from \"norma:console\"";
    let out = Command::new(&bin)
        .args(["shell", "-c", ascii_brace_snippet])
        .output()
        .expect("run faber shell -c with single-quoted brace before import");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "{\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    let out = run_with_stdin(
        &bin,
        &["shell", "-c", "-"],
        &format!("{ascii_brace_snippet}\n"),
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "{\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");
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

#[cfg(unix)]
#[test]
fn interactive_pty_paste_rerun_save_test_and_locale_end_to_end() {
    use std::io::Read;
    use std::os::unix::io::{FromRawFd, OwnedFd};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let temp = tempfile::tempdir().expect("temp dir");
    // Hard-link `faber` as `fsh` on the same filesystem so `current_exe()` resolves to `.../fsh`
    // (not `.../faber`), proving both interactive execution and `:test` work even when `fsh` is
    // not a symlink to a sibling `faber` binary.
    let exe_dir = faber_bin()
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(|| temp.path().to_path_buf());
    let link_dir = tempfile::Builder::new()
        .prefix("fsh-hardlink-")
        .tempdir_in(&exe_dir)
        .expect("hardlink temp dir");
    let fsh = link_dir.path().join("fsh");
    if fs::hard_link(faber_bin(), &fsh).is_err() {
        std::os::unix::fs::symlink(faber_bin(), &fsh).expect("create fsh symlink fallback");
    }

    let mut master_raw: libc::c_int = -1;
    let mut slave_raw: libc::c_int = -1;
    // SAFETY: `openpty` writes two valid file descriptors when returning 0.
    let rc = unsafe {
        libc::openpty(
            &raw mut master_raw,
            &raw mut slave_raw,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0, "openpty failed");
    // SAFETY: `openpty` returned 0, so both descriptors are owned and open.
    let master_fd = unsafe { OwnedFd::from_raw_fd(master_raw) };
    // SAFETY: `openpty` returned 0, so `slave_raw` is owned and open.
    let slave_fd = unsafe { OwnedFd::from_raw_fd(slave_raw) };

    let stdin_fd = slave_fd.try_clone().expect("clone slave stdin");
    let stdout_fd = slave_fd.try_clone().expect("clone slave stdout");
    let stderr_fd = slave_fd.try_clone().expect("clone slave stderr");

    let mut cmd = Command::new(&fsh);
    cmd.current_dir(temp.path())
        .stdin(Stdio::from(stdin_fd))
        .stdout(Stdio::from(stdout_fd))
        .stderr(Stdio::from(stderr_fd));
    {
        use std::os::unix::process::CommandExt;
        // Make the slave PTY the child's controlling terminal so writing `\x03` (Ctrl-C) to the
        // master delivers a real kernel SIGINT to the foreground process group.
        // SAFETY: `setsid` and `ioctl(0, TIOCSCTTY, 0)` are async-signal-safe in `pre_exec`.
        unsafe {
            cmd.pre_exec(|| {
                let _sid = libc::setsid();
                let _ctty = libc::ioctl(0, libc::TIOCSCTTY.into(), 0);
                Ok(())
            });
        }
    }
    let mut child = cmd.spawn().expect("spawn interactive fsh in pty");
    drop(slave_fd);

    let mut master_writer = std::fs::File::from(master_fd.try_clone().expect("clone master"));
    let mut master_reader = std::fs::File::from(master_fd);

    // Disable blocking hang on reader thread drop by keeping reads bounded to EOF when child exits.
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let reader_handle = std::thread::spawn(move || {
        let mut buf = [0_u8; 1024];
        loop {
            match master_reader.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if tx.send(buf[..n].to_vec()).is_err() {
                        break;
                    }
                }
            }
        }
    });

    let mut transcript = String::new();
    let wait_for = |buf: &mut String, needle: &str, min_offset: usize| -> usize {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(pos) = buf[min_offset..].find(needle) {
                return min_offset + pos + needle.len();
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for `{needle}` after offset {min_offset}; transcript so far:\n{buf:?}"
            );
            match rx.recv_timeout(remaining.min(Duration::from_millis(200))) {
                Ok(chunk) => buf.push_str(&String::from_utf8_lossy(&chunk)),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    assert!(
                        buf[min_offset..].contains(needle),
                        "pty closed before `{needle}` appeared; transcript:\n{buf:?}"
                    );
                }
            }
        }
    };

    // 1. Opening banner, bracketed-paste enable sequence, and prompt.
    let mut cursor = wait_for(&mut transcript, "fsh> ", 0);
    assert!(
        transcript.contains("\x1b[?2004h"),
        "expected bracketed paste enable sequence in:\n{transcript:?}"
    );
    assert!(transcript.contains("paste a Faber snippet to run"));

    // 2. Bracketed paste with markdown fences and Unicode glyphs (`←`).
    master_writer
        .write_all(b"\x1b[200~```faber\nlet signed x \xe2\x86\x90 6 * 7\nprint x\n```\x1b[201~")
        .expect("write bracketed paste");
    master_writer.flush().expect("flush paste");
    cursor = wait_for(&mut transcript, "[pasted 2 lines]", cursor);
    cursor = wait_for(&mut transcript, "42", cursor);
    cursor = wait_for(&mut transcript, "fsh> ", cursor);

    // 3. `:rerun` replays last snippet in a fresh JIT child process.
    master_writer.write_all(b":rerun\r").expect("write :rerun");
    master_writer.flush().expect("flush :rerun");
    cursor = wait_for(&mut transcript, "42", cursor);
    cursor = wait_for(&mut transcript, "fsh> ", cursor);

    // 3b. Pasted program inherits terminal stdin and can read interactive input via read_line().
    let interactive_stdin_snippet = concat!(
        "\x1b[200~",
        "import from \"norma:console\"\n",
        "main {\n",
        "    console.write_line(\"ASK:\")\n",
        "    let string ∪ none got ← console.read_line()\n",
        "    print \"ECHO:\" + (got coalesce \"<eof>\")\n",
        "}\n",
        "\x1b[201~",
    );
    master_writer
        .write_all(interactive_stdin_snippet.as_bytes())
        .expect("write interactive stdin paste");
    master_writer
        .flush()
        .expect("flush interactive stdin paste");
    cursor = wait_for(&mut transcript, "ASK:", cursor);
    master_writer
        .write_all(b"from-tty\r")
        .expect("write child stdin line");
    master_writer.flush().expect("flush child stdin line");
    cursor = wait_for(&mut transcript, "ECHO:from-tty", cursor);
    cursor = wait_for(&mut transcript, "fsh> ", cursor);

    // 3c. Ctrl-C during a blocking child interrupts the child (`[exit 130]`) and keeps fsh alive.
    let blocking_snippet = concat!(
        "\x1b[200~",
        "import from \"norma:console\"\n",
        "main {\n",
        "    console.write_line(\"WAIT:\")\n",
        "    let string ∪ none ? ← console.read_line()\n",
        "}\n",
        "\x1b[201~",
    );
    master_writer
        .write_all(blocking_snippet.as_bytes())
        .expect("write blocking paste");
    master_writer.flush().expect("flush blocking paste");
    cursor = wait_for(&mut transcript, "WAIT:", cursor);
    master_writer.write_all(&[0x03]).expect("send ctrl-c");
    master_writer.flush().expect("flush ctrl-c");
    cursor = wait_for(&mut transcript, "[exit 130]", cursor);
    cursor = wait_for(&mut transcript, "fsh> ", cursor);

    // 4. `:locale la` switches default locale and prompt.
    master_writer
        .write_all(b":locale la\r")
        .expect("write :locale la");
    master_writer.flush().expect("flush :locale");
    cursor = wait_for(&mut transcript, "locale set to la (entry: incipit)", cursor);
    cursor = wait_for(&mut transcript, "fsh[la]> ", cursor);

    // 5. Latin bare statement paste wraps in `incipit { ... }`.
    master_writer
        .write_all(b"\x1b[200~scribe \"salve-pty\"\x1b[201~")
        .expect("write la paste");
    master_writer.flush().expect("flush la paste");
    cursor = wait_for(&mut transcript, "salve-pty", cursor);
    cursor = wait_for(&mut transcript, "fsh[la]> ", cursor);

    // 5b. Unmarked structured Latin `+++ faber` + `+++ faber test` inherits session `:locale la`.
    let unmarked_la_test = concat!(
        "\x1b[200~",
        "+++ faber\n",
        "@ publica\n",
        "functio bis(signatus n) → signatus {\n",
        "    redde n * 2\n",
        "}\n\n",
        "+++ faber test\n",
        "proba \"bis\" {\n",
        "    adfirma bis(3) ≡ 6\n",
        "}\n",
        "\x1b[201~",
    );
    master_writer
        .write_all(unmarked_la_test.as_bytes())
        .expect("write unmarked la structured test");
    master_writer
        .flush()
        .expect("flush unmarked la structured test");
    cursor = wait_for(&mut transcript, "1 passed", cursor);
    cursor = wait_for(&mut transcript, "fsh[la]> ", cursor);

    // 6. `:save` persists the last snippet to disk.
    let saved_path = temp.path().join("saved-la.fab");
    master_writer
        .write_all(format!(":save {}\r", saved_path.display()).as_bytes())
        .expect("write :save");
    master_writer.flush().expect("flush :save");
    cursor = wait_for(&mut transcript, "saved ", cursor);
    cursor = wait_for(&mut transcript, "fsh[la]> ", cursor);
    assert!(
        fs::read_to_string(&saved_path)
            .expect("read saved snippet")
            .contains("functio bis(signatus n)"),
        "expected saved snippet to contain last pasted Latin test module"
    );

    // 7. Manual `:paste` mode with a test-only English frontmatter snippet auto-runs `faber test`.
    master_writer.write_all(b":paste\r").expect("write :paste");
    master_writer.flush().expect("flush :paste");
    cursor = wait_for(&mut transcript, "...> ", cursor);
    let manual_test_snippet = concat!(
        "+++ toml\r",
        "locale = \"en\"\r",
        "\r",
        "+++ faber\r",
        "@ public\r",
        "fn dbl(signed n) → signed {\r",
        "    return n * 2\r",
        "}\r",
        "\r",
        "+++ faber test\r",
        "test \"dbl\" {\r",
        "    assert dbl(21) ≡ 42\r",
        "}\r",
        ":run\r",
    );
    master_writer
        .write_all(manual_test_snippet.as_bytes())
        .expect("write manual paste");
    master_writer.flush().expect("flush manual paste");
    cursor = wait_for(&mut transcript, "1 passed", cursor);
    wait_for(&mut transcript, "fsh[la]> ", cursor);

    // 8. `:quit` exits cleanly and restores bracketed paste mode.
    master_writer.write_all(b":quit\r").expect("write :quit");
    master_writer.flush().expect("flush :quit");
    let status = child.wait().expect("wait for interactive fsh");
    // Drain any remaining PTY output before joining.
    drop(master_writer);
    while let Ok(chunk) = rx.recv_timeout(Duration::from_millis(500)) {
        transcript.push_str(&String::from_utf8_lossy(&chunk));
    }
    drop(reader_handle.join());

    assert!(
        status.success(),
        "interactive fsh exited {status:?}\n{transcript:?}"
    );
    assert!(
        transcript.contains("\x1b[?2004l"),
        "expected bracketed paste disable sequence on exit:\n{transcript:?}"
    );
}

#[cfg(unix)]
#[test]
fn canary_complexity_report_fab_passes_tests_and_runs_via_fsh_shebang() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let script = repo_root.join("scripta/complexity-report.fab");
    assert!(
        script.is_file(),
        "missing canary script {}",
        script.display()
    );

    // 1. Co-located `+++ faber test` suite passes.
    let test_out = Command::new(faber_bin())
        .args(["test", &script.display().to_string()])
        .output()
        .expect("faber test complexity-report.fab");
    assert!(
        test_out.status.success(),
        "faber test failed: stdout={} stderr={}",
        String::from_utf8_lossy(&test_out.stdout),
        String::from_utf8_lossy(&test_out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&test_out.stdout).contains("5 passed"),
        "expected 5 passing tests, got:\n{}",
        String::from_utf8_lossy(&test_out.stdout)
    );

    // 2. Direct execution via `#!/usr/bin/env fsh` with temp `fsh` symlink on PATH.
    let temp = tempfile::tempdir().expect("temp dir");
    let bin_dir = temp.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    let _fsh = create_fsh_symlink(&bin_dir);
    let existing_path = std::env::var_os("PATH").unwrap_or_default();
    let mut path_entries = vec![bin_dir];
    path_entries.extend(std::env::split_paths(&existing_path));
    let joined_path = std::env::join_paths(path_entries).expect("join PATH");

    let sample = concat!(
        r#"{"name":"crates/faber/src/a.rs","kind":"unit","spaces":[{"name":"big_fn","kind":"function","start_line":10,"metrics":{"cyclomatic":{"sum":18.0}},"spaces":[{"name":"nested","kind":"function","start_line":15,"metrics":{"cyclomatic":{"sum":4.0}},"spaces":[]}]},{"name":"small_fn","kind":"function","start_line":30,"metrics":{"cyclomatic":{"sum":3.0}},"spaces":[]}]}"#,
        "\n",
        r#"{"name":"crates/radix-lexer/src/lex.rs","kind":"unit","spaces":[{"name":"scan","kind":"function","start_line":5,"metrics":{"cyclomatic":{"sum":14.0}},"spaces":[]}]}"#,
        "\n",
        r#"{"name":"crates/faber/src/a_test.rs","kind":"unit","spaces":[{"name":"test_it","kind":"function","start_line":7,"metrics":{"cyclomatic":{"sum":6.0}},"spaces":[]}]}"#,
        "\n",
    );

    // Gate mode exits 1 when over budget and prints separate test census + truncation.
    let mut child = Command::new(&script)
        .args(["--budget", "5", "--top", "1", "--include-tests", "--gate"])
        .env("PATH", &joined_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("exec complexity-report.fab");
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(sample.as_bytes()).expect("write jsonl");
    }
    let out = child.wait_with_output().expect("wait canary");
    assert_eq!(out.status.code(), Some(1), "gate should exit 1: {out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("=== complexity census · 3 files"),
        "{stdout}"
    );
    assert!(stdout.contains("POOLED (production)"), "{stdout}");
    assert!(
        stdout.contains("big_fn  (crates/faber/src/a.rs:10)"),
        "{stdout}"
    );
    assert!(stdout.contains("... and 1 more"), "{stdout}");
    assert!(
        stdout.contains("=== test surfaces (separate census) ==="),
        "{stdout}"
    );
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");

    // Empty input exits 2 with a clear stderr message.
    let mut empty_child = Command::new(&script)
        .env("PATH", &joined_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("exec complexity-report.fab on empty stdin");
    drop(empty_child.stdin.take());
    let empty_out = empty_child.wait_with_output().expect("wait empty canary");
    assert_eq!(empty_out.status.code(), Some(2), "{empty_out:?}");
    assert!(String::from_utf8_lossy(&empty_out.stderr).contains("no production functions scored"));
}

#[test]
fn ir_only_input_is_refused_by_run_and_shell_routes() {
    let dir = tempfile::tempdir().unwrap();
    let hir_path = dir.path().join("hir.fab");
    fs::write(&hir_path, "+++ sexp hir\n(hir)\n").unwrap();
    let shell_hir = Command::new(faber_bin())
        .args(["shell"])
        .arg(&hir_path)
        .output()
        .unwrap();
    assert!(!shell_hir.status.success(), "{shell_hir:?}");
    assert!(String::from_utf8_lossy(&shell_hir.stderr).contains("cannot run an IR-only file"));

    // Invalid IR-only HIR enters the portable HIR loader and fails closed without source fallback.
    let run_bad_hir = Command::new(faber_bin())
        .args(["run"])
        .arg(&hir_path)
        .output()
        .unwrap();
    assert!(!run_bad_hir.status.success(), "{run_bad_hir:?}");

    // Non-HIR IR-only sections remain refused at the CLI boundary.
    let mir_path = dir.path().join("mir.fab");
    fs::write(&mir_path, "+++ sexp mir\n(mir)\n").unwrap();
    for command in ["run", "shell"] {
        let output = Command::new(faber_bin())
            .arg(command)
            .arg(&mir_path)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{command}: {output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("cannot run an IR-only file"));
    }
    let output = Command::new(faber_bin())
        .args(["shell", "-e", "+++ sexp mir\n(mir)\n"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot run an IR-only file"));
}

#[cfg(unix)]
#[test]
fn script_path_reports_canonical_file_for_fsh_and_null_for_inline() {
    let temp = tempfile::tempdir().expect("temp dir");
    let dir = temp.path().join("scripts");
    fs::create_dir_all(&dir).expect("scripts dir");
    let script = dir.join("where.fab");
    fs::write(
        &script,
        "\
+++ toml
locale = \"en\"

+++ faber
import from \"norma:console\"
import from \"norma:process\"

main {
    let string ∪ none p ← process.script_path()
    console.out ⇇ \"§\\n\"(p coalesce \"<null>\")
}
",
    )
    .expect("write script");
    let canonical = fs::canonicalize(&script).expect("canonicalize script");
    let link = temp.path().join("where-link.fab");
    std::os::unix::fs::symlink(&script, &link).expect("symlink script");
    let fsh = create_fsh_symlink(temp.path());

    // 1. `fsh <file>` and `fsh <symlink>` both report the canonical target path.
    for target in [&script, &link] {
        let out = Command::new(&fsh)
            .arg(target)
            .output()
            .expect("run fsh <file>");
        assert!(out.status.success(), "{out:?}");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("{}\n", canonical.display())
        );
        assert_eq!(String::from_utf8_lossy(&out.stderr), "");
    }

    // 2. `fsh -c` reports `null`.
    let inline_out = Command::new(&fsh)
        .args([
            "-c",
            "import from \"norma:console\"\nimport from \"norma:process\"\nconsole.out ⇇ \"§\\n\"(process.script_path() coalesce \"<null>\")",
        ])
        .output()
        .expect("run fsh -c");
    assert!(inline_out.status.success(), "{inline_out:?}");
    assert_eq!(String::from_utf8_lossy(&inline_out.stdout), "<null>\n");
    assert_eq!(String::from_utf8_lossy(&inline_out.stderr), "");

    // 3. `faber run --no-package <file>` reports the real path, never a staged scratch copy.
    let run_out = Command::new(faber_bin())
        .args(["run", "--no-package", &script.display().to_string()])
        .output()
        .expect("run faber run --no-package");
    assert!(run_out.status.success(), "{run_out:?}");
    assert_eq!(
        String::from_utf8_lossy(&run_out.stdout),
        format!("{}\n", script.display())
    );
}
