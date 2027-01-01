//! Integration coverage for `faber emit -p/--pass` single-unit HIR pass pipelines (`#4859`).

use std::fs;
use std::io::Write as _;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use radix_hir_fhir::{SCHEMA_VERSION, wire_shape_hash};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";

const ANSWER_SOURCE: &str = "\
fn answer() → signed {
    return 3
}

main {
}
";

fn faber_bare() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_faber-bare"))
}

fn shell_quote(path: &Path) -> String {
    let text = path.to_string_lossy();
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).expect("write fixture executable");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod 0755");
    path
}

fn pass_caps_json(name: &str) -> String {
    let shape = wire_shape_hash();
    format!(
        r#"{{"protocol_version":1,"role":"pass","name":"{name}","description":"fixture pass {name}","supports_package":false,"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}}}}"#
    )
}

fn install_literal_pass(dir: &Path, name: &str, awk_expr: &str, transform_log: &Path) -> PathBuf {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    fs::write(&caps_path, pass_caps_json(name)).expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    printf 'transform\\n' >> {}\n    awk '{{\n      if (match($0, /\\(literal \\(int [0-9]+\\)\\)/)) {{\n        before = substr($0, 1, RSTART - 1)\n        seg = substr($0, RSTART, RLENGTH)\n        after = substr($0, RSTART + RLENGTH)\n        sub(/\\(literal \\(int /, \"\", seg)\n        sub(/\\)\\)/, \"\", seg)\n        val = {awk_expr}\n        printf \"%s(literal (int %d))%s\\n\", before, val, after\n      }} else {{\n        print $0\n      }}\n    }}'\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(transform_log),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

fn install_raw_pass(dir: &Path, name: &str, transform_body: &str, transform_log: &Path) -> PathBuf {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    fs::write(&caps_path, pass_caps_json(name)).expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    printf 'transform\\n' >> {}\n    {transform_body}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(transform_log),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

fn install_mock_hir_emitter(dir: &Path, name: &str, emit_log: &Path) -> PathBuf {
    let caps_path = dir.join(format!("{name}.emit.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":1,"target":"{name}","description":"Mock HIR emitter","output_extension":"txt","supports_package":false,"supports_emit_library":true,"input_tiers":[{{"tier":"hir","schema_version":{SCHEMA_VERSION}}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write emitter caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  emit)\n    printf 'emit\\n' >> {}\n    has_lib=no\n    for arg in \"$@\"; do\n      if [ \"$arg\" = \"--library\" ]; then\n        has_lib=yes\n      fi\n    done\n    val=$(awk 'match($0, /\\(literal \\(int [0-9]+\\)\\)/) {{\n      seg = substr($0, RSTART, RLENGTH)\n      sub(/\\(literal \\(int /, \"\", seg)\n      sub(/\\)\\)/, \"\", seg)\n      print seg\n      exit\n    }}')\n    printf 'mockhir:library=%s;literal=%s\\n' \"$has_lib\" \"$val\"\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(emit_log),
    );
    write_executable(dir, &format!("faber-emit-{name}"), &script)
}

fn install_mock_mir_emitter(dir: &Path, name: &str, emit_log: &Path) -> PathBuf {
    let caps_path = dir.join(format!("{name}.emit.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":1,"target":"{name}","description":"Mock MIR emitter","output_extension":"txt","supports_package":false,"input_tiers":[{{"tier":"mir","schema_version":2}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write mir emitter caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  emit)\n    printf 'emit\\n' >> {}\n    printf 'mockmir\\n'\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(emit_log),
    );
    write_executable(dir, &format!("faber-emit-{name}"), &script)
}

fn bare_command(plugin_dir: &Path, home_dir: &Path) -> Command {
    let mut cmd = Command::new(faber_bare());
    cmd.env("HOME", home_dir)
        .env("FABER_BARE_PLUGIN_DIR", plugin_dir)
        .env("PATH", "/usr/bin:/bin")
        .env_remove(PHASE_COUNTS_ENV)
        .env_remove("FABER_TOOLCHAIN_DIR")
        .env_remove("LIBRARY_HOME");
    cmd
}

fn run_with_stdin(cmd: &mut Command, stdin_text: &str) -> Output {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn faber-bare");
    {
        let stdin = child.stdin.as_mut().expect("stdin pipe");
        stdin.write_all(stdin_text.as_bytes()).expect("write stdin");
    }
    child.wait_with_output().expect("wait for faber-bare")
}

fn line_count(path: &Path) -> usize {
    if !path.exists() {
        return 0;
    }
    fs::read_to_string(path)
        .expect("read counter file")
        .lines()
        .count()
}

#[test]
fn pass_emit_ordering_stdin_destinations_and_phase_counts() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    let work_dir = temp.path().join("work");
    fs::create_dir_all(&plugin_dir).expect("create plugin dir");
    fs::create_dir_all(&home_dir).expect("create home dir");
    fs::create_dir_all(&work_dir).expect("create work dir");

    let add1_log = temp.path().join("add1.count");
    let double_log = temp.path().join("double.count");
    let emitter_log = temp.path().join("mockhir.count");

    install_literal_pass(&plugin_dir, "add1", "seg + 1", &add1_log);
    install_literal_pass(&plugin_dir, "double", "seg * 2", &double_log);
    install_mock_hir_emitter(&plugin_dir, "mockhir", &emitter_log);

    let source_path = work_dir.join("answer.fab");
    fs::write(&source_path, ANSWER_SOURCE).expect("write answer.fab");

    // 1. Zero-pass `emit -t hir` baseline remains untouched.
    let zero_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-t", "hir"])
        .arg(&source_path)
        .output()
        .expect("run zero-pass emit");
    assert!(
        zero_out.status.success(),
        "zero-pass emit -t hir failed: {}",
        String::from_utf8_lossy(&zero_out.stderr)
    );
    let zero_hir = String::from_utf8(zero_out.stdout).expect("UTF-8 HIR");
    assert!(
        zero_hir.contains("(literal (int 3))"),
        "baseline HIR must contain initial literal 3:\n{zero_hir}"
    );
    assert_eq!(line_count(&add1_log), 0);
    assert_eq!(line_count(&double_log), 0);
    assert_eq!(line_count(&emitter_log), 0);

    // 2. Interleaved `[add1, double]` -> (3 + 1) * 2 = 8 on `-t hir`, with phase counts.
    let hir_counts_path = temp.path().join("hir-counts.json");
    let hir_add_double = bare_command(&plugin_dir, &home_dir)
        .env(PHASE_COUNTS_ENV, &hir_counts_path)
        .args(["emit", "-p", "add1", "--pass", "double", "-t", "hir"])
        .arg(&source_path)
        .output()
        .expect("run [add1, double] -t hir");
    assert!(
        hir_add_double.status.success(),
        "[add1, double] -t hir failed: {}",
        String::from_utf8_lossy(&hir_add_double.stderr)
    );
    let hir_add_double_text = String::from_utf8(hir_add_double.stdout).expect("UTF-8 HIR");
    assert!(
        hir_add_double_text.starts_with("+++ toml\n")
            && hir_add_double_text.contains("\n+++ sexp hir sha256:"),
        "expected framed portable HIR document:\n{hir_add_double_text}"
    );
    assert!(
        hir_add_double_text.contains("(literal (int 8))"),
        "expected (literal (int 8)) for [add1, double]:\n{hir_add_double_text}"
    );
    let hir_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&hir_counts_path).expect("read hir counts"))
            .expect("parse hir counts JSON");
    assert_eq!(hir_counts["preflight"]["analyses"], 1);
    assert_eq!(hir_counts["prepare"]["analyses"], 0);
    assert_eq!(hir_counts["transport"]["prepare_subprocesses"], 0);
    assert_eq!(hir_counts["plugin"]["launches"], 0);

    // 3. Reversed `[double, add1]` -> (3 * 2) + 1 = 7 on `-t hir`.
    let hir_double_add = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "--pass", "double", "-p", "add1", "-t", "hir"])
        .arg(&source_path)
        .output()
        .expect("run [double, add1] -t hir");
    assert!(
        hir_double_add.status.success(),
        "[double, add1] -t hir failed: {}",
        String::from_utf8_lossy(&hir_double_add.stderr)
    );
    let hir_double_add_text = String::from_utf8(hir_double_add.stdout).expect("UTF-8 HIR");
    assert!(
        hir_double_add_text.contains("(literal (int 7))"),
        "expected (literal (int 7)) for [double, add1]:\n{hir_double_add_text}"
    );

    // 4. Repeated `[add1, add1]` -> 3 + 1 + 1 = 5 on `-t hir`.
    let hir_repeat = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "add1", "-t", "hir"])
        .arg(&source_path)
        .output()
        .expect("run [add1, add1] -t hir");
    assert!(
        hir_repeat.status.success(),
        "[add1, add1] -t hir failed: {}",
        String::from_utf8_lossy(&hir_repeat.stderr)
    );
    let hir_repeat_text = String::from_utf8(hir_repeat.stdout).expect("UTF-8 HIR");
    assert!(
        hir_repeat_text.contains("(literal (int 5))"),
        "expected (literal (int 5)) for [add1, add1]:\n{hir_repeat_text}"
    );

    // 5. External single-HIR emitter (`mockhir`) with `[add1, double]`:
    //    exactly 1 initial frontend analysis and 1 final terminal emitter dispatch.
    let emitter_counts_path = temp.path().join("emitter-counts.json");
    let before_emit_count = line_count(&emitter_log);
    let ext_out = bare_command(&plugin_dir, &home_dir)
        .env(PHASE_COUNTS_ENV, &emitter_counts_path)
        .args(["emit", "-p", "add1", "--pass", "double", "-t", "mockhir"])
        .arg(&source_path)
        .output()
        .expect("run [add1, double] -t mockhir");
    assert!(
        ext_out.status.success(),
        "[add1, double] -t mockhir failed: {}",
        String::from_utf8_lossy(&ext_out.stderr)
    );
    assert_eq!(
        String::from_utf8(ext_out.stdout).expect("UTF-8 stdout"),
        "mockhir:library=no;literal=8\n"
    );
    assert_eq!(line_count(&emitter_log) - before_emit_count, 1);
    let ext_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&emitter_counts_path).expect("read emitter counts"))
            .expect("parse emitter counts JSON");
    assert_eq!(ext_counts["preflight"]["analyses"], 1);
    assert_eq!(ext_counts["prepare"]["analyses"], 0);
    assert_eq!(ext_counts["transport"]["prepare_subprocesses"], 0);
    assert_eq!(ext_counts["plugin"]["capability_probes"], 1);
    assert_eq!(ext_counts["plugin"]["launches"], 1);

    // 6. `--library` and `-o <file>` on `-t mockhir` with `[double, add1]` -> 7.
    let emitted_file = temp.path().join("nested").join("out.txt");
    let before_emit_count = line_count(&emitter_log);
    let lib_out = bare_command(&plugin_dir, &home_dir)
        .args([
            "emit",
            "-p",
            "double",
            "--pass",
            "add1",
            "-t",
            "mockhir",
            "--library",
            "-o",
        ])
        .arg(&emitted_file)
        .arg(&source_path)
        .output()
        .expect("run --library -o");
    assert!(
        lib_out.status.success(),
        "--library -o failed: {}",
        String::from_utf8_lossy(&lib_out.stderr)
    );
    assert_eq!(
        fs::read_to_string(&emitted_file).expect("read emitted file"),
        "mockhir:library=yes;literal=7\n"
    );
    assert_eq!(line_count(&emitter_log) - before_emit_count, 1);

    // 7. Stdin (`-`) input works cleanly through passes into `-t hir` and `-t mockhir`.
    let mut stdin_hir_cmd = bare_command(&plugin_dir, &home_dir);
    stdin_hir_cmd.args(["emit", "-p", "add1", "--pass", "double", "-t", "hir", "-"]);
    let stdin_hir_out = run_with_stdin(&mut stdin_hir_cmd, ANSWER_SOURCE);
    assert!(
        stdin_hir_out.status.success(),
        "stdin -t hir failed: {}",
        String::from_utf8_lossy(&stdin_hir_out.stderr)
    );
    let stdin_hir_text = String::from_utf8(stdin_hir_out.stdout).expect("UTF-8 stdin HIR");
    assert!(
        stdin_hir_text.contains("(literal (int 8))"),
        "stdin -t hir should yield literal 8:\n{stdin_hir_text}"
    );

    let before_emit_count = line_count(&emitter_log);
    let mut stdin_ext_cmd = bare_command(&plugin_dir, &home_dir);
    stdin_ext_cmd.args(["emit", "-p", "double", "-p", "add1", "-t", "mockhir", "-"]);
    let stdin_ext_out = run_with_stdin(&mut stdin_ext_cmd, ANSWER_SOURCE);
    assert!(
        stdin_ext_out.status.success(),
        "stdin -t mockhir failed: {}",
        String::from_utf8_lossy(&stdin_ext_out.stderr)
    );
    assert_eq!(
        String::from_utf8(stdin_ext_out.stdout).expect("UTF-8 stdin mockhir"),
        "mockhir:library=no;literal=7\n"
    );
    assert_eq!(line_count(&emitter_log) - before_emit_count, 1);
}

#[test]
fn pass_emit_failures_preserve_sentinel_and_incompatible_routes_skip_transforms() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    let work_dir = temp.path().join("work");
    fs::create_dir_all(&plugin_dir).expect("create plugin dir");
    fs::create_dir_all(&home_dir).expect("create home dir");
    fs::create_dir_all(&work_dir).expect("create work dir");

    let add1_log = temp.path().join("add1.count");
    let fail_log = temp.path().join("fail.count");
    let badhir_log = temp.path().join("badhir.count");
    let mockhir_log = temp.path().join("mockhir.count");
    let mockmir_log = temp.path().join("mockmir.count");

    install_literal_pass(&plugin_dir, "add1", "seg + 1", &add1_log);
    install_raw_pass(
        &plugin_dir,
        "fail",
        "printf '{\"protocol_version\":1,\"kind\":\"refusal\",\"category\":\"pass\",\"target\":\"fail\",\"message\":\"intentional pass refusal\"}\\n' >&2\nexit 65",
        &fail_log,
    );
    install_raw_pass(
        &plugin_dir,
        "badhir",
        "sed 's/answer\\.fab/mutated_identity.fab/g'",
        &badhir_log,
    );
    install_mock_hir_emitter(&plugin_dir, "mockhir", &mockhir_log);
    install_mock_mir_emitter(&plugin_dir, "mockmir", &mockmir_log);

    let source_path = work_dir.join("answer.fab");
    fs::write(&source_path, ANSWER_SOURCE).expect("write answer.fab");

    // 1. Failing pass chain leaves pre-existing sentinel `-o` file untouched and emits 0 times.
    let sentinel = temp.path().join("sentinel.out");
    fs::write(&sentinel, "SENTINEL_UNTOUCHED\n").expect("write sentinel");

    let fail_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "fail", "-t", "mockhir", "-o"])
        .arg(&sentinel)
        .arg(&source_path)
        .output()
        .expect("run failing pass chain");
    assert!(
        !fail_out.status.success(),
        "failing pass must exit non-zero"
    );
    assert_eq!(
        fs::read_to_string(&sentinel).expect("read sentinel"),
        "SENTINEL_UNTOUCHED\n"
    );
    assert_eq!(line_count(&mockhir_log), 0);

    // 2. C1-rejected pass output (`badhir`) leaves sentinel untouched and emits 0 times.
    let c1_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "badhir", "-t", "mockhir", "-o"])
        .arg(&sentinel)
        .arg(&source_path)
        .output()
        .expect("run C1-rejected pass chain");
    assert!(!c1_out.status.success(), "C1 rejection must exit non-zero");
    assert_eq!(
        fs::read_to_string(&sentinel).expect("read sentinel"),
        "SENTINEL_UNTOUCHED\n"
    );
    assert_eq!(line_count(&mockhir_log), 0);

    // 3. Failing pass on `-t hir` also leaves sentinel untouched.
    let hir_fail_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "fail", "-t", "hir", "-o"])
        .arg(&sentinel)
        .arg(&source_path)
        .output()
        .expect("run failing pass on -t hir");
    assert!(
        !hir_fail_out.status.success(),
        "failing pass on -t hir must exit non-zero"
    );
    assert_eq!(
        fs::read_to_string(&sentinel).expect("read sentinel"),
        "SENTINEL_UNTOUCHED\n"
    );

    // 4. Incompatible routes fail BEFORE any pass `transform` executes (0 transform increments!).
    let pkg_dir = temp.path().join("pkg");
    fs::create_dir_all(pkg_dir.join("src")).expect("create pkg src");
    fs::write(
        pkg_dir.join("faber.toml"),
        "[package]\nname = \"demo\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write faber.toml");
    fs::write(pkg_dir.join("src/main.fab"), ANSWER_SOURCE).expect("write pkg main.fab");

    let before_add1 = line_count(&add1_log);
    let incompatible_cases: Vec<Vec<String>> = vec![
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "hir".into(),
            "--package".into(),
            source_path.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "hir".into(),
            pkg_dir.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "hir".into(),
            pkg_dir.join("faber.toml").display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "mockhir".into(),
            "--with-tests".into(),
            source_path.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "clif".into(),
            source_path.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "mockmir".into(),
            source_path.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-p".into(),
            "missing_pass".into(),
            "-t".into(),
            "hir".into(),
            source_path.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-p".into(),
            "bad/pass".into(),
            "-t".into(),
            "hir".into(),
            source_path.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "hir".into(),
            "--cache".into(),
            source_path.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "mockhir".into(),
            "--format".into(),
            source_path.display().to_string(),
        ],
    ];

    for argv in &incompatible_cases {
        let out = bare_command(&plugin_dir, &home_dir)
            .args(argv)
            .output()
            .expect("run incompatible route");
        assert!(
            !out.status.success(),
            "incompatible route should fail: {argv:?}"
        );
    }

    assert_eq!(
        line_count(&add1_log),
        before_add1,
        "incompatible routes must fail before any pass transform executes"
    );
    assert_eq!(
        line_count(&mockmir_log),
        0,
        "mockmir must never be dispatched"
    );
    assert_eq!(
        line_count(&mockhir_log),
        0,
        "mockhir must never be dispatched on incompatible routes"
    );

    // Regression: a failing package diagnostic policy next to a single `.fab` file must emit its
    // diagnostic exactly once on stderr on both zero-pass and pass-bearing `emit -t hir`.
    let bad_policy_dir = temp.path().join("bad-policy-pkg");
    std::fs::create_dir_all(&bad_policy_dir).expect("create bad-policy dir");
    std::fs::write(
        bad_policy_dir.join("faber.toml"),
        "[package]\nname = \"bad-policy\"\nversion = \"0.1.0\"\n\n[diagnostics]\ndeny = [\"UNKNOWN_SELECTOR_9999\"]\n",
    )
    .expect("write bad faber.toml");
    let bad_policy_src = bad_policy_dir.join("app.fab");
    std::fs::write(&bad_policy_src, ANSWER_SOURCE).expect("write bad-policy app.fab");

    for argv in [
        vec![
            "emit".into(),
            "-t".into(),
            "hir".into(),
            bad_policy_src.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "add1".into(),
            "-t".into(),
            "hir".into(),
            bad_policy_src.display().to_string(),
        ],
    ] {
        let out = bare_command(&plugin_dir, &home_dir)
            .args(&argv)
            .output()
            .expect("run bad diagnostic policy");
        assert!(
            !out.status.success(),
            "bad diagnostic policy should fail: {argv:?}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        let count = stderr.matches("UNKNOWN_SELECTOR_9999").count();
        assert_eq!(
            count, 1,
            "diagnostic should appear exactly once on stderr for {argv:?}, got:\n{stderr}"
        );
    }
}
