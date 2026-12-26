#![cfg(feature = "lir")]
//! End-to-end tests for whole-program linked package LIR transport (#909).

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn run_faber(args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    cmd.args(args).stdin(Stdio::null());
    for (key, value) in env {
        cmd.env(key, value);
    }
    cmd.output().expect("spawn faber binary")
}

fn decode_and_validate_lir(doc: &str) -> radix_lir::Program {
    let payload = doc
        .strip_prefix("+++ sexp lir\n")
        .unwrap_or_else(|| panic!("missing `+++ sexp lir` header in:\n{doc}"));
    let program = radix_lir::sexp::decode(payload).expect("decode linked LIR");
    radix_lir::validate(&program).expect("validate linked LIR");
    program
}

fn assert_unique_symbols(program: &radix_lir::Program) {
    let fn_names: Vec<&str> = program.functions.iter().map(|f| f.name.as_str()).collect();
    let unique_fns: HashSet<&str> = fn_names.iter().copied().collect();
    assert_eq!(
        unique_fns.len(),
        fn_names.len(),
        "duplicate LIR function names: {fn_names:?}"
    );
    let entry_names: Vec<&str> = program.entries.iter().map(|e| e.name.as_str()).collect();
    let unique_entries: HashSet<&str> = entry_names.iter().copied().collect();
    assert_eq!(
        unique_entries.len(),
        entry_names.len(),
        "duplicate LIR entry names: {entry_names:?}"
    );
}

fn write_duplicate_helper_package(root: &Path, mod_b_value: i64) {
    let src = root.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"dup-lir\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        src.join("mod_a.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn helper(signed x) → signed {\n    return x + 10\n}\n",
    )
    .expect("write mod_a");
    fs::write(
        src.join("mod_b.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn helper(signed x) → signed {{\n    return x + {mod_b_value}\n}}\n"
        ),
    )
    .expect("write mod_b");
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./mod_a\" let mod_a\nimport from \"./mod_b\" let mod_b\n\nfn total(signed n) → signed {\n    return mod_a.helper(n) + mod_b.helper(n)\n}\n\nmain {\n    let signed out ← total(1)\n}\n",
    )
    .expect("write main");
}

#[test]
fn package_lir_links_duplicate_module_local_names_and_manifest_input() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_duplicate_helper_package(dir.path(), 20);

    let dir_arg = dir.path().to_str().expect("utf-8");
    let manifest_path = dir.path().join("faber.toml");
    let manifest_arg = manifest_path.to_str().expect("utf-8");

    let from_dir = run_faber(&["emit", "--target", "lir", dir_arg], &[]);
    assert!(
        from_dir.status.success(),
        "emit --target lir <pkg-dir> failed:\n{}",
        String::from_utf8_lossy(&from_dir.stderr)
    );
    let doc = String::from_utf8(from_dir.stdout).expect("utf-8");
    let program = decode_and_validate_lir(&doc);
    assert_unique_symbols(&program);

    let helpers: Vec<&str> = program
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .filter(|name| name.starts_with("helper_f"))
        .collect();
    assert_eq!(
        helpers.len(),
        2,
        "expected two disambiguated helper symbols, got: {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        program
            .entries
            .iter()
            .any(|e| e.kind == radix_lir::EntryKind::Main && e.name == "main"),
        "expected main entry"
    );

    let from_manifest = run_faber(&["emit", "--target", "lir", manifest_arg], &[]);
    assert!(
        from_manifest.status.success(),
        "emit --target lir <faber.toml> failed:\n{}",
        String::from_utf8_lossy(&from_manifest.stderr)
    );
    assert_eq!(
        String::from_utf8(from_manifest.stdout).expect("utf-8"),
        doc,
        "package dir and faber.toml inputs must emit identical LIR"
    );

    // `--cache` stays single-file only.
    let cache_refused = run_faber(&["emit", "--target", "lir", "--cache", dir_arg], &[]);
    assert!(!cache_refused.status.success());
}

#[test]
fn package_lir_lowers_cross_module_generic_specialization() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"gen-lir\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        src.join("math.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn identity<T>(T value) → T {\n    return value\n}\n",
    )
    .expect("write math");
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./math\" let math\n\nmain {\n    let signed n ← math.identity<signed>(7)\n    let bool b ← math.identity<bool>(true)\n}\n",
    )
    .expect("write main");

    let run = run_faber(
        &[
            "emit",
            "--target",
            "lir",
            dir.path().to_str().expect("utf-8"),
        ],
        &[],
    );
    assert!(
        run.status.success(),
        "cross-module generic specialization failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let doc = String::from_utf8(run.stdout).expect("utf-8");
    let program = decode_and_validate_lir(&doc);
    assert_unique_symbols(&program);
    assert!(
        program.functions.len() >= 2,
        "expected specialized generic function(s) plus entry"
    );
}

#[test]
fn package_lir_lowers_norma_console_with_sibling_module() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"norma-lir\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        src.join("greeter.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn answer() → signed {\n    return 42\n}\n",
    )
    .expect("write greeter");
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\nimport from \"./greeter\" let greeter\n\nmain {\n    let signed x ← greeter.answer()\n}\n",
    )
    .expect("write main");

    let run = run_faber(
        &[
            "emit",
            "--target",
            "lir",
            dir.path().to_str().expect("utf-8"),
        ],
        &[],
    );
    assert!(
        run.status.success(),
        "Norma package LIR emit failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let doc = String::from_utf8(run.stdout).expect("utf-8");
    let program = decode_and_validate_lir(&doc);
    assert_unique_symbols(&program);
    assert!(
        program.functions.iter().any(|f| f.name == "answer"),
        "expected sibling function `answer` in linked Norma package LIR"
    );

    // Unlowered Norma console I/O ops fail closed with an explicit named refusal, never a panic.
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\nimport from \"./greeter\" let greeter\n\nmain {\n    console.out ⇇ \"answer=§\\n\"(greeter.answer())\n}\n",
    )
    .expect("write console.out main");
    let refused = run_faber(
        &[
            "emit",
            "--target",
            "lir",
            dir.path().to_str().expect("utf-8"),
        ],
        &[],
    );
    assert_eq!(
        refused.status.code(),
        Some(faber_cli::exit_status::DATA_ERROR),
        "unlowered Norma console I/O must exit DATA_ERROR:\n{}",
        String::from_utf8_lossy(&refused.stderr)
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("unsupported MIR feature"),
        "expected explicit named refusal for unlowered Norma I/O, got: {stderr}"
    );
}

#[test]
fn package_lir_warm_cache_hits_and_invalidates_on_sibling_edit() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_duplicate_helper_package(dir.path(), 20);
    let pkg_arg = dir.path().to_str().expect("utf-8");

    let counts1 = dir.path().join("counts1.json");
    let counts2 = dir.path().join("counts2.json");
    let counts3 = dir.path().join("counts3.json");

    let first = run_faber(
        &["emit", "--target", "lir", pkg_arg],
        &[("FABER_PHASE_COUNTS_PATH", counts1.to_str().expect("utf-8"))],
    );
    assert!(
        first.status.success(),
        "first emit failed:\n{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_doc = String::from_utf8(first.stdout).expect("utf-8");
    let r1: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&counts1).expect("read counts1")).expect("json1");
    assert_eq!(r1["package_mode"], true);
    assert_eq!(r1["ir_cache"]["enabled"], true);
    assert_eq!(r1["ir_cache"]["exact_hits"], 0);
    assert_eq!(r1["ir_cache"]["exact_misses"], 1);

    // Second run must hit the warm cache with identical output.
    let second = run_faber(
        &["emit", "--target", "lir", pkg_arg],
        &[("FABER_PHASE_COUNTS_PATH", counts2.to_str().expect("utf-8"))],
    );
    assert!(
        second.status.success(),
        "second emit failed:\n{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let second_doc = String::from_utf8(second.stdout).expect("utf-8");
    assert_eq!(second_doc, first_doc);
    let r2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&counts2).expect("read counts2")).expect("json2");
    assert_eq!(r2["ir_cache"]["exact_hits"], 1);
    assert_eq!(r2["ir_cache"]["exact_misses"], 0);

    // Mutate non-entry sibling module -> cache miss and updated LIR output.
    write_duplicate_helper_package(dir.path(), 99);
    let third = run_faber(
        &["emit", "--target", "lir", pkg_arg],
        &[("FABER_PHASE_COUNTS_PATH", counts3.to_str().expect("utf-8"))],
    );
    assert!(
        third.status.success(),
        "third emit failed:\n{}",
        String::from_utf8_lossy(&third.stderr)
    );
    let third_doc = String::from_utf8(third.stdout).expect("utf-8");
    assert_ne!(
        third_doc, first_doc,
        "mutating sibling module must update emitted LIR"
    );
    assert!(
        third_doc.contains("99"),
        "updated LIR must reflect edited sibling constant 99"
    );
    let r3: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&counts3).expect("read counts3")).expect("json3");
    assert_eq!(r3["ir_cache"]["exact_hits"], 0);
    assert_eq!(r3["ir_cache"]["exact_misses"], 1);
}

#[cfg(unix)]
#[test]
fn external_lir_plugin_supports_package_emit_build_and_refuses_with_tests() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let pkg_dir = dir.path().join("sample-pkg");
    fs::create_dir_all(&pkg_dir).expect("create pkg dir");
    write_duplicate_helper_package(&pkg_dir, 20);

    let bin_dir = dir.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("create bin dir");
    let plugin_path = bin_dir.join("faber-emit-mocklir");
    let script = concat!(
        "#!/bin/sh\n",
        "case \"$1\" in\n",
        "  capabilities)\n",
        "    printf '%s\\n' '{\"protocol_version\":1,\"target\":\"mocklir\",\"description\":\"Mock package LIR emitter\",\"output_extension\":\"o\",\"supports_package\":true,\"supports_build\":true,\"distinct_build_verb\":true,\"supports_run\":false,\"input_tiers\":[\"lir\"],\"schema_versions\":{\"lir\":1},\"test_emission\":{\"version\":1,\"supported\":true,\"layouts\":[\"inline\"],\"supports_entryless_library\":false,\"supports_test_only_inputs\":false}}'\n",
        "    ;;\n",
        "  emit|build)\n",
        "    cat\n",
        "    ;;\n",
        "  *)\n",
        "    exit 2\n",
        "    ;;\n",
        "esac\n",
    );
    fs::write(&plugin_path, script).expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_path, perms).expect("chmod");

    let path_env = format!(
        "{}:{}",
        bin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let pkg_arg = pkg_dir.to_str().expect("utf-8");

    let emit_out = run_faber(
        &["emit", "--target", "mocklir", pkg_arg],
        &[("PATH", &path_env)],
    );
    assert!(
        emit_out.status.success(),
        "external LIR plugin package emit failed:\n{}",
        String::from_utf8_lossy(&emit_out.stderr)
    );
    let bundled = String::from_utf8(emit_out.stdout).expect("utf-8");
    let lir_section = bundled
        .split("+++ sexp lir\n")
        .nth(1)
        .expect("bundled LIR section");
    let program =
        radix_lir::sexp::decode(lir_section).expect("decode bundled LIR from plugin stdin");
    radix_lir::validate(&program).expect("validate bundled LIR");
    assert_unique_symbols(&program);

    let out_dir = dir.path().join("out");
    let build_out = run_faber(
        &[
            "build",
            "--target",
            "mocklir",
            pkg_arg,
            "-o",
            out_dir.to_str().expect("utf-8"),
        ],
        &[("PATH", &path_env)],
    );
    assert!(
        build_out.status.success(),
        "external LIR plugin package build failed:\n{}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let artifact = out_dir.join("sample-pkg.o");
    assert!(artifact.is_file(), "expected {}", artifact.display());

    // `--with-tests` package-envelope refusal remains active for LIR plugins.
    let with_tests = run_faber(
        &["emit", "--target", "mocklir", "--with-tests", pkg_arg],
        &[("PATH", &path_env)],
    );
    assert!(
        !with_tests.status.success(),
        "`--with-tests` must remain refused for package LIR plugins"
    );
    let stderr = String::from_utf8_lossy(&with_tests.stderr);
    assert!(
        stderr.contains("does not support package envelope transport for `--with-tests`"),
        "unexpected refusal message: {stderr}"
    );

    // Host-linked ISA object emitters (`output_extension: "o"`, `supports_build: false`,
    // `input_tiers: ["lir"]`, `supports_package: true`) pass both build and run dispatch.
    let isa_caps: faber_emitter_protocol::Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":true,"supports_build":false,"supports_run":false,"input_tiers":["lir"],"schema_versions":{"lir":1}}"#,
    )
    .expect("parse isa capabilities");
    assert!(isa_caps.is_host_linked_object_emitter());
    isa_caps
        .check_host_run(true, |_| true)
        .expect("package run dispatch must succeed for host-linked isa object emitter");
}
