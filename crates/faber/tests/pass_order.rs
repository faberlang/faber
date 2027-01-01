//! End-to-end noncommuting HIR pass ordering proof with pure-Faber pass binaries (`#4866`).
//!
//! Builds `native/passes/add-one` and `native/passes/double` into native CLIF executables,
//! wraps each in a thin invocation counter inside an isolated plugin directory alongside a
//! real `faber-emit-swift` shim backed by `faber_emit_swift::PLUGIN`, and executes all three
//! noncommuting pipelines (`[add-one, double] -> 8`, `[double, add-one] -> 7`,
//! `[add-one, add-one] -> 5`) through `faber-bare emit` to both `-t hir` and `-t swift`.

#![cfg(unix)]

use std::fs;
use std::io::Read as _;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use faber_emitter_protocol::faber_emitter_api::{EmitterOptions, EmitterRequest, InProcessEmitter};
use radix_hir::{HirExpressionKind, HirItemKind, HirLiteral, HirStatementKind};
use radix_hir_fhir::loaded::reconstruct;

const SHIM_VERB_ENV: &str = "FABER_PASS_ORDER_SWIFT_VERB";
const SHIM_LIB_ENV: &str = "FABER_PASS_ORDER_SWIFT_LIB";
const SHIM_OUT_ENV: &str = "FABER_PASS_ORDER_SWIFT_OUT";
const SHIM_ERR_ENV: &str = "FABER_PASS_ORDER_SWIFT_ERR";

const FIXTURE_SOURCE: &str = "\
+++ toml
locale = \"en\"

+++ faber
@ public
fn target() → signed {
    return 3
}

@ public
fn control() → signed {
    return 3
}

main {
    let string label ← \"3\"
    assert label ≡ \"3\"
}
";

const OVERFLOW_SECOND_STAGE_SOURCE: &str = "\
+++ toml
locale = \"en\"

+++ faber
@ public
fn target() → signed {
    return 5000000000000000000
}

@ public
fn control() → signed {
    return 3
}

main {
    let string label ← \"3\"
    assert label ≡ \"3\"
}
";

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/faber has workspace root")
        .to_path_buf()
}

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

fn build_pure_faber_pass(
    native_home: &Path,
    pkg_dir: &Path,
    out_dir: &Path,
    bin_name: &str,
) -> PathBuf {
    let output = Command::new(faber_bare())
        .args(["build", "-t", "clif", "--library-home"])
        .arg(native_home)
        .arg("--out-dir")
        .arg(out_dir)
        .arg(pkg_dir)
        .output()
        .expect("build pure-Faber pass binary");
    assert!(
        output.status.success(),
        "failed to build {bin_name}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let built = out_dir.join(bin_name);
    assert!(
        built.is_file(),
        "expected built pass executable at {}",
        built.display()
    );
    built
}

fn install_counting_pass_wrapper(
    plugin_dir: &Path,
    pass_name: &str,
    real_bin: &Path,
    log_path: &Path,
) -> PathBuf {
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$1\" >> {}\nexec {} \"$@\"\n",
        shell_quote(log_path),
        shell_quote(real_bin),
    );
    write_executable(plugin_dir, &format!("faber-pass-{pass_name}"), &script)
}

fn install_swift_emitter_shim(plugin_dir: &Path, io_dir: &Path, log_path: &Path) -> PathBuf {
    fs::create_dir_all(io_dir).expect("create swift shim io dir");
    let test_exe = std::env::current_exe().expect("current integration test binary");
    let script = format!(
        "#!/bin/sh\nverb=\"$1\"\nshift || true\nprintf '%s\\n' \"$verb\" >> {log}\nlib=0\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"--library\" ]; then\n    lib=1\n  fi\ndone\nout_file={io}/out.$$\nerr_file={io}/err.$$\n{v_env}=\"$verb\" {l_env}=\"$lib\" {o_env}=\"$out_file\" {e_env}=\"$err_file\" {exe} --exact pass_order::swift_plugin_shim --nocapture >/dev/null 2>&1\nrc=$?\nif [ -f \"$out_file\" ]; then cat \"$out_file\"; fi\nif [ -f \"$err_file\" ]; then cat \"$err_file\" >&2; fi\nexit \"$rc\"\n",
        log = shell_quote(log_path),
        io = shell_quote(io_dir),
        v_env = SHIM_VERB_ENV,
        l_env = SHIM_LIB_ENV,
        o_env = SHIM_OUT_ENV,
        e_env = SHIM_ERR_ENV,
        exe = shell_quote(&test_exe),
    );
    write_executable(plugin_dir, "faber-emit-swift", &script)
}

fn bare_emit_command(plugin_dir: &Path, home_dir: &Path) -> Command {
    let mut cmd = Command::new(faber_bare());
    cmd.env("HOME", home_dir)
        .env("FABER_BARE_PLUGIN_DIR", plugin_dir)
        .env("PATH", "/usr/bin:/bin")
        .env_remove("FABER_TOOLCHAIN_DIR")
        .env_remove("LIBRARY_HOME");
    cmd
}

fn count_verb(log_path: &Path, verb: &str) -> usize {
    if !log_path.exists() {
        return 0;
    }
    fs::read_to_string(log_path)
        .expect("read invocation log")
        .lines()
        .filter(|line| *line == verb)
        .count()
}

fn extract_fn_return_int(document: &str, target_fn_name: &str) -> u64 {
    let split =
        radix::module::driver::split_frontmatter(document).expect("valid framed HIR document");
    let hir_section = split.hir_section().expect("+++ sexp hir section");
    let artifact = radix_hir_fhir::decode_sexp(hir_section.content).expect("decode HIR");
    let unit = reconstruct(artifact).expect("reconstruct HIR");
    for item in &unit.artifact.hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = unit.interner.resolve(func.name);
            if name == target_fn_name {
                let body = func.body.as_ref().expect("function has body");
                let stmt = body.statements.first().expect("return statement");
                if let HirStatementKind::Return(Some(expr)) = &stmt.kind
                    && let HirExpressionKind::Literal(HirLiteral::Int(val)) = expr.kind
                {
                    return val;
                }
                panic!("unexpected body shape for `{target_fn_name}`");
            }
        }
    }
    panic!("function `{target_fn_name}` not found in HIR");
}

fn extract_entry_string_literal(document: &str) -> String {
    let split =
        radix::module::driver::split_frontmatter(document).expect("valid framed HIR document");
    let hir_section = split.hir_section().expect("+++ sexp hir section");
    let artifact = radix_hir_fhir::decode_sexp(hir_section.content).expect("decode HIR");
    let unit = reconstruct(artifact).expect("reconstruct HIR");
    let entry = unit.artifact.hir.entry.as_ref().expect("entry block");
    for stmt in &entry.statements {
        if let HirStatementKind::Local(local) = &stmt.kind
            && let Some(init) = &local.init
            && let HirExpressionKind::Literal(HirLiteral::String(sym)) = init.kind
        {
            return unit.interner.resolve(sym).to_owned();
        }
    }
    panic!("string literal binding not found in main entry");
}

fn extract_swift_fn_body(swift_code: &str, fn_name: &str) -> String {
    let marker = format!("func {fn_name}()");
    let start = swift_code
        .find(&marker)
        .unwrap_or_else(|| panic!("missing `{marker}` in Swift output:\n{swift_code}"));
    let rest = &swift_code[start..];
    let end = rest.find("\n}").map_or(rest.len(), |idx| idx + 2);
    rest[..end].to_owned()
}

#[test]
fn swift_plugin_shim() {
    let Some(verb) = std::env::var_os(SHIM_VERB_ENV) else {
        return;
    };
    let verb = verb.to_string_lossy();
    let out_path = PathBuf::from(std::env::var_os(SHIM_OUT_ENV).expect("shim out path"));
    let err_path = PathBuf::from(std::env::var_os(SHIM_ERR_ENV).expect("shim err path"));

    match verb.as_ref() {
        "capabilities" => {
            let caps = faber_emit_swift::PLUGIN
                .capabilities_json()
                .expect("swift capabilities");
            fs::write(&out_path, caps).expect("write swift capabilities");
            std::process::exit(0);
        }
        "emit" => {
            let mut input = String::new();
            std::io::stdin()
                .read_to_string(&mut input)
                .expect("read stdin in swift shim");
            let library = std::env::var_os(SHIM_LIB_ENV).is_some_and(|val| val == "1");
            let req = EmitterRequest::emit_document(&input).with_options(EmitterOptions {
                library,
                ..EmitterOptions::default()
            });
            match faber_emit_swift::PLUGIN.execute(req) {
                Ok(payload) => {
                    fs::write(&out_path, &payload.bytes).expect("write swift output");
                    std::process::exit(0);
                }
                Err(err) => {
                    fs::write(&err_path, err.to_stderr_bytes()).expect("write swift refusal");
                    std::process::exit(i32::from(err.status()));
                }
            }
        }
        other => {
            let msg = format!(
                "{{\"kind\":\"refusal\",\"category\":\"usage\",\"issue\":\"swift_usage_error\",\"target\":\"swift\",\"shape\":\"cli\",\"message\":\"unexpected verb: {other}\"}}\n"
            );
            fs::write(&err_path, msg).expect("write usage error");
            std::process::exit(64);
        }
    }
}

#[test]
fn pure_faber_passes_preserve_noncommuting_order_counts_and_sentinel() {
    let root = workspace_root();
    let native_home = root.join("native");
    let temp = tempfile::tempdir().expect("create isolated temp dir");
    let raw_passes_dir = temp.path().join("raw-passes");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    let work_dir = temp.path().join("work");
    let shim_io_dir = temp.path().join("swift-shim-io");
    fs::create_dir_all(&raw_passes_dir).expect("create raw passes dir");
    fs::create_dir_all(&plugin_dir).expect("create plugin dir");
    fs::create_dir_all(&home_dir).expect("create home dir");
    fs::create_dir_all(&work_dir).expect("create work dir");

    let add_one_bin = build_pure_faber_pass(
        &native_home,
        &native_home.join("passes/add-one"),
        &raw_passes_dir,
        "faber-pass-add-one",
    );
    let double_bin = build_pure_faber_pass(
        &native_home,
        &native_home.join("passes/double"),
        &raw_passes_dir,
        "faber-pass-double",
    );

    let add_one_log = temp.path().join("add-one.log");
    let double_log = temp.path().join("double.log");
    let swift_log = temp.path().join("swift.log");

    install_counting_pass_wrapper(&plugin_dir, "add-one", &add_one_bin, &add_one_log);
    install_counting_pass_wrapper(&plugin_dir, "double", &double_bin, &double_log);
    install_swift_emitter_shim(&plugin_dir, &shim_io_dir, &swift_log);

    let source_path = work_dir.join("fixture.fab");
    fs::write(&source_path, FIXTURE_SOURCE).expect("write fixture.fab");

    let cases: [(&[&str], u64, usize, usize); 3] = [
        (&["add-one", "double"], 8, 1, 1),
        (&["double", "add-one"], 7, 1, 1),
        (&["add-one", "add-one"], 5, 2, 0),
    ];

    for (passes, expected, expected_add, expected_double) in cases {
        let mut hir_args = vec!["emit".to_owned()];
        for pass in passes {
            hir_args.push("-p".to_owned());
            hir_args.push((*pass).to_owned());
        }
        hir_args.push("-t".to_owned());
        hir_args.push("hir".to_owned());

        let prev_add = count_verb(&add_one_log, "transform");
        let prev_double = count_verb(&double_log, "transform");
        let hir_out = bare_emit_command(&plugin_dir, &home_dir)
            .args(&hir_args)
            .arg(&source_path)
            .output()
            .expect("run emit -t hir");
        assert!(
            hir_out.status.success(),
            "emit {passes:?} -t hir failed:\n{}",
            String::from_utf8_lossy(&hir_out.stderr)
        );
        assert_eq!(
            count_verb(&add_one_log, "transform") - prev_add,
            expected_add
        );
        assert_eq!(
            count_verb(&double_log, "transform") - prev_double,
            expected_double
        );

        let hir_doc = String::from_utf8(hir_out.stdout).expect("UTF-8 HIR output");
        assert_eq!(extract_fn_return_int(&hir_doc, "target"), expected);
        assert_eq!(extract_fn_return_int(&hir_doc, "control"), 3);
        assert_eq!(extract_entry_string_literal(&hir_doc), "3");

        let mut swift_args = vec!["emit".to_owned()];
        for pass in passes {
            swift_args.push("-p".to_owned());
            swift_args.push((*pass).to_owned());
        }
        swift_args.push("-t".to_owned());
        swift_args.push("swift".to_owned());

        let prev_add = count_verb(&add_one_log, "transform");
        let prev_double = count_verb(&double_log, "transform");
        let prev_swift = count_verb(&swift_log, "emit");
        let swift_out = bare_emit_command(&plugin_dir, &home_dir)
            .args(&swift_args)
            .arg(&source_path)
            .output()
            .expect("run emit -t swift");
        assert!(
            swift_out.status.success(),
            "emit {passes:?} -t swift failed:\n{}",
            String::from_utf8_lossy(&swift_out.stderr)
        );
        assert_eq!(
            count_verb(&add_one_log, "transform") - prev_add,
            expected_add
        );
        assert_eq!(
            count_verb(&double_log, "transform") - prev_double,
            expected_double
        );
        assert_eq!(count_verb(&swift_log, "emit") - prev_swift, 1);

        let swift_code = String::from_utf8(swift_out.stdout).expect("UTF-8 Swift output");
        let target_fn_swift = extract_swift_fn_body(&swift_code, "target");
        let control_fn_swift = extract_swift_fn_body(&swift_code, "control");
        assert!(
            target_fn_swift.contains(&format!("return {expected}")),
            "expected `return {expected}` in target():\n{target_fn_swift}"
        );
        assert!(
            control_fn_swift.contains("return 3"),
            "expected `return 3` in control():\n{control_fn_swift}"
        );
        assert!(
            swift_code.contains("\"3\""),
            "expected untouched string literal \"3\" in Swift output:\n{swift_code}"
        );
    }

    // Failing second stage (`add-one` succeeds on 5000000000000000000, `double` overflows)
    // must exit non-zero with 0 stdout bytes, leave pre-existing `-o <sentinel>` untouched,
    // and never invoke `faber-emit-swift`.
    let overflow_source = work_dir.join("overflow.fab");
    fs::write(&overflow_source, OVERFLOW_SECOND_STAGE_SOURCE).expect("write overflow.fab");
    let sentinel = temp.path().join("sentinel.swift");
    fs::write(&sentinel, "SENTINEL_UNTOUCHED\n").expect("write sentinel");

    let prev_add = count_verb(&add_one_log, "transform");
    let prev_double = count_verb(&double_log, "transform");
    let prev_swift = count_verb(&swift_log, "emit");
    let fail_out = bare_emit_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add-one", "-p", "double", "-t", "swift", "-o"])
        .arg(&sentinel)
        .arg(&overflow_source)
        .output()
        .expect("run failing second stage");
    assert!(
        !fail_out.status.success(),
        "overflowing second stage must exit non-zero"
    );
    assert!(
        fail_out.stdout.is_empty(),
        "failing pass pipeline must emit 0 bytes to stdout, got:\n{}",
        String::from_utf8_lossy(&fail_out.stdout)
    );
    let fail_stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert!(
        fail_stderr.contains("integer_overflow") || fail_stderr.contains("overflow"),
        "expected overflow refusal on stderr, got:\n{fail_stderr}"
    );
    assert_eq!(
        fs::read_to_string(&sentinel).expect("read sentinel"),
        "SENTINEL_UNTOUCHED\n"
    );
    assert_eq!(count_verb(&add_one_log, "transform") - prev_add, 1);
    assert_eq!(count_verb(&double_log, "transform") - prev_double, 1);
    assert_eq!(count_verb(&swift_log, "emit") - prev_swift, 0);
}
