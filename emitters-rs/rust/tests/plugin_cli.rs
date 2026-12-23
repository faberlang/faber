//! CLI contract integration tests for the `faber-emit-rust` external plugin binary.

use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn plugin_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_faber-emit-rust"))
}

fn find_faber_bin() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FABER") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".faber/bin/faber");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn prepare_hir(faber: &PathBuf, source: &str) -> String {
    let dir = tempfile::tempdir().expect("tempdir for hir input");
    let input = dir.path().join("case.fab");
    std::fs::write(&input, source).expect("write faber source");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir"])
        .arg(&input)
        .output()
        .expect("run faber emit --target hir");
    assert!(
        output.status.success(),
        "faber emit --target hir failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("valid utf-8 HIR document")
}

#[test]
fn capabilities_reports_protocol_v1_and_hir_schema() {
    let output = Command::new(plugin_bin())
        .arg("capabilities")
        .output()
        .expect("run capabilities");
    assert!(output.status.success(), "{output:?}");

    let payload: Value = serde_json::from_slice(&output.stdout).expect("valid JSON");
    assert_eq!(payload["protocol_version"], 1);
    assert_eq!(payload["target"], "rust");
    #[cfg(windows)]
    assert_eq!(payload["output_extension"], "exe");
    #[cfg(not(windows))]
    assert_eq!(payload["output_extension"], "");
    assert_eq!(payload["supports_package"], true);
    assert_eq!(payload["supports_build"], true);
    assert_eq!(payload["distinct_build_verb"], true);
    assert_eq!(payload["supports_emit_library"], true);
    assert_eq!(payload["library_output_extension"], "rlib");
    assert_eq!(payload["supports_run"], false);
    assert_eq!(payload["input_tiers"], serde_json::json!(["hir"]));
    assert_eq!(
        payload["schema_versions"]["hir"],
        serde_json::json!(radix_hir_fhir::SCHEMA_VERSION)
    );
}

#[test]
fn missing_subcommand_returns_usage_refusal() {
    let output = Command::new(plugin_bin()).output().expect("run no args");
    assert_eq!(output.status.code(), Some(64));
    let refusal: Value = serde_json::from_slice(&output.stderr).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["category"], "usage");
    assert_eq!(refusal["target"], "rust");
}

#[test]
fn missing_hir_section_returns_data_error_refusal() {
    let mut child = Command::new(plugin_bin())
        .arg("emit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"+++ toml\n\n+++ sexp mir\n(mir)\n")
        .unwrap();
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(65));
    let refusal: Value = serde_json::from_slice(&output.stderr).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["category"], "section");
    assert_eq!(refusal["target"], "rust");
}

#[test]
fn malformed_sexp_returns_hir_codec_refusal() {
    let mut child = Command::new(plugin_bin())
        .arg("emit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"+++ sexp hir\n(not-a-valid-hir\n")
        .unwrap();
    let output = child.wait_with_output().expect("wait");
    assert_eq!(output.status.code(), Some(65));
    let refusal: Value = serde_json::from_slice(&output.stderr).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["category"], "hir_codec");
    assert_eq!(refusal["target"], "rust");
}

#[test]
fn emit_stdin_and_output_file_and_json_roundtrip() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping live CLI roundtrip: no `faber` binary found");
        return;
    };
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\nfn add(signed a, signed b) → signed {\n    return a + b\n}\nmain {\n    console.out ⇇ \"§\\n\"(add(2, 3))\n}\n";
    let hir = prepare_hir(&faber, source);

    // 1. Emit to stdout via stdin
    let mut child = Command::new(plugin_bin())
        .arg("emit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(hir.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait");
    assert!(
        output.status.success(),
        "emit failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let rust = String::from_utf8(output.stdout).expect("utf-8 rust");
    assert!(rust.contains("fn add("), "{rust}");
    assert!(rust.contains("fn main()"), "{rust}");

    // 2. Emit to `-o` file from input file with `--json`
    let dir = tempfile::tempdir().expect("tempdir");
    let in_path = dir.path().join("input.hir.fab");
    let out_path = dir.path().join("out.json");
    std::fs::write(&in_path, &hir).expect("write input");

    let status = Command::new(plugin_bin())
        .args([
            "emit",
            in_path.to_str().unwrap(),
            "-o",
            out_path.to_str().unwrap(),
            "--json",
        ])
        .status()
        .expect("run emit -o --json");
    assert!(status.success());
    let json_text = std::fs::read_to_string(&out_path).expect("read json output");
    let json: Value = serde_json::from_str(&json_text).expect("valid json");
    assert_eq!(json["target"], "rust");
    assert!(
        json["code"]
            .as_str()
            .is_some_and(|code| code.contains("fn add(")),
        "{json}"
    );
}

#[test]
fn emit_empty_package_dir_returns_refusal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let output = Command::new(plugin_bin())
        .args(["emit", dir.path().to_str().unwrap()])
        .output()
        .expect("run emit on empty dir");
    assert_eq!(output.status.code(), Some(65));
    let refusal: Value = serde_json::from_slice(&output.stderr).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["target"], "rust");
}

#[cfg(unix)]
#[test]
fn faber_package_dispatch_matches_builtin_rust_emitter() {
    use std::os::unix::fs::PermissionsExt;

    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping live package parity test: no `faber` binary found");
        return;
    };

    let pkg = tempfile::tempdir().expect("package tempdir");
    let src = pkg.path().join("src");
    std::fs::create_dir_all(&src).expect("create src/");
    std::fs::write(
        pkg.path().join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[build]\nkind = \"bin\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write faber.toml");
    std::fs::write(
        src.join("model.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         class Point {\n\
             let signed x\n\
             let signed y\n\
             @ public\n\
             fn norm2() → signed {\n\
                 return self.x * self.x + self.y * self.y\n\
             }\n\
         }\n",
    )
    .expect("write model.fab");
    std::fs::write(
        src.join("math.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"./model\" let { Point }\n\n\
         @ public\n\
         fn scale_norm(Point p, signed k) → signed {\n\
             return p.norm2() * k\n\
         }\n\n\
         @ public\n\
         fn checked_div(signed a, signed b) → signed ⇥ string {\n\
             if b ≡ 0 {\n\
                 throw \"division by zero\"\n\
             }\n\
             return a / b\n\
         }\n",
    )
    .expect("write math.fab");
    std::fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"./model\" let { Point }\n\
         import from \"./math\" math\n\n\
         main {\n\
             let Point p ← Point { x ← 3, y ← 4 }\n\
             let signed scaled ← math.scale_norm(p, 2)\n\
             let signed quotient ← math.checked_div(scaled, 5) ⊥ 0\n\
             print quotient\n\
         }\n",
    )
    .expect("write main.fab");

    let isolated_home = tempfile::tempdir().expect("isolated home tempdir");
    let real_bin = plugin_bin();
    let real_bin_dir = real_bin
        .parent()
        .expect("plugin binary has parent directory");
    let inherited_path = std::env::var("PATH").unwrap_or_default();
    let direct_path = format!("{}:{inherited_path}", real_bin_dir.display());

    // 1. Direct `faber emit --target rust` resolved to this workspace's `faber-emit-rust`
    let builtin_out = Command::new(&faber)
        .args(["emit", "--target", "rust", pkg.path().to_str().unwrap()])
        .env("HOME", isolated_home.path())
        .env("PATH", &direct_path)
        .output()
        .expect("run faber emit --target rust");
    assert!(
        builtin_out.status.success(),
        "direct rust emit failed ({}): {}",
        builtin_out.status,
        String::from_utf8_lossy(&builtin_out.stderr)
    );
    let builtin_rust = String::from_utf8(builtin_out.stdout).expect("utf-8 direct rust");

    // 2. External plugin dispatch through real `faber` package transport (`package.json` v1)
    let shim_dir = tempfile::tempdir().expect("shim tempdir");
    let shim_path = shim_dir.path().join("faber-emit-rustext");
    let shim_script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then\n  \"{}\" capabilities | sed 's/\"target\": \"rust\"/\"target\": \"rustext\"/'\n  exit $?\nfi\nexec \"{}\" \"$@\"\n",
        real_bin.display(),
        real_bin.display(),
    );
    std::fs::write(&shim_path, shim_script).expect("write shim");
    std::fs::set_permissions(&shim_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod shim");

    let plugin_path = format!("{}:{inherited_path}", shim_dir.path().display());

    let external_out = Command::new(&faber)
        .args(["emit", "--target", "rustext", pkg.path().to_str().unwrap()])
        .env("HOME", isolated_home.path())
        .env("PATH", &plugin_path)
        .output()
        .expect("run external faber emit --target rustext");
    assert!(
        external_out.status.success(),
        "external rustext emit failed ({}): {}",
        external_out.status,
        String::from_utf8_lossy(&external_out.stderr)
    );
    let external_rust = String::from_utf8(external_out.stdout).expect("utf-8 external rust");

    assert_eq!(
        external_rust, builtin_rust,
        "external package emitter output diverged from builtin Rust emitter"
    );
}

#[cfg(unix)]
#[test]
fn faber_package_transitive_types_snake_case_and_console_collision_match_builtin() {
    use std::os::unix::fs::PermissionsExt;

    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping live package edge-case parity test: no `faber` binary found");
        return;
    };

    let pkg = tempfile::tempdir().expect("package tempdir");
    let src = pkg.path().join("src");
    std::fs::create_dir_all(&src).expect("create src/");
    std::fs::write(
        pkg.path().join("faber.toml"),
        "[package]\nname = \"edge\"\nversion = \"0.1.0\"\n\n\
         [build]\nkind = \"bin\"\nrust_field_names = \"snake_case\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write faber.toml");
    // Local `console.fab` forces compatibility console mount to `__faber_compat_console_0`.
    std::fs::write(
        src.join("console.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         fn banner() → string {\n\
             return \"ok\"\n\
         }\n",
    )
    .expect("write console.fab");
    // Transitive type module not imported directly by `main.fab`.
    std::fs::write(
        src.join("types.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         class ItemRecord {\n\
             let signed totalCount\n\
             let string itemLabel\n\
         }\n",
    )
    .expect("write types.fab");
    std::fs::write(
        src.join("api.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"./types\" types\n\n\
         @ public\n\
         fn make_item(signed count, string label) → types.ItemRecord {\n\
             return types.ItemRecord { totalCount ← count, itemLabel ← label }\n\
         }\n",
    )
    .expect("write api.fab");
    std::fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"./api\" api\n\
         import from \"./console\" local_console\n\n\
         main {\n\
             let _ item ← api.make_item(7, local_console.banner())\n\
             print item.totalCount\n\
         }\n",
    )
    .expect("write main.fab");

    let isolated_home = tempfile::tempdir().expect("isolated home tempdir");
    let real_bin = plugin_bin();
    let real_bin_dir = real_bin
        .parent()
        .expect("plugin binary has parent directory");
    let inherited_path = std::env::var("PATH").unwrap_or_default();
    let direct_path = format!("{}:{inherited_path}", real_bin_dir.display());

    let builtin_out = Command::new(&faber)
        .args(["emit", "--target", "rust", pkg.path().to_str().unwrap()])
        .env("HOME", isolated_home.path())
        .env("PATH", &direct_path)
        .output()
        .expect("run faber emit --target rust");
    assert!(
        builtin_out.status.success(),
        "direct rust emit failed ({}): {}",
        builtin_out.status,
        String::from_utf8_lossy(&builtin_out.stderr)
    );
    let builtin_rust = String::from_utf8(builtin_out.stdout).expect("utf-8 direct rust");

    let shim_dir = tempfile::tempdir().expect("shim tempdir");
    let shim_path = shim_dir.path().join("faber-emit-rustext");
    let shim_script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then\n  \"{}\" capabilities | sed 's/\"target\": \"rust\"/\"target\": \"rustext\"/'\n  exit $?\nfi\nexec \"{}\" \"$@\"\n",
        real_bin.display(),
        real_bin.display(),
    );
    std::fs::write(&shim_path, shim_script).expect("write shim");
    std::fs::set_permissions(&shim_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod shim");

    let plugin_path = format!("{}:{inherited_path}", shim_dir.path().display());

    let external_out = Command::new(&faber)
        .args(["emit", "--target", "rustext", pkg.path().to_str().unwrap()])
        .env("HOME", isolated_home.path())
        .env("PATH", &plugin_path)
        .output()
        .expect("run external faber emit --target rustext");
    assert!(
        external_out.status.success(),
        "external rustext emit failed ({}): {}",
        external_out.status,
        String::from_utf8_lossy(&external_out.stderr)
    );
    let external_rust = String::from_utf8(external_out.stdout).expect("utf-8 external rust");

    assert!(
        external_rust.contains("pub mod __faber_compat_console_0"),
        "expected collision-avoiding compat console module"
    );
    assert!(
        external_rust.contains("pub total_count: i64"),
        "expected snake_case field naming from faber.toml"
    );
    assert_eq!(
        external_rust, builtin_rust,
        "external edge-case package emitter output diverged from builtin Rust emitter"
    );
}

#[cfg(unix)]
fn install_rustext_shim(dir: &std::path::Path) -> String {
    use std::os::unix::fs::PermissionsExt;

    let shim_path = dir.join("faber-emit-rustext");
    let real_bin = plugin_bin();
    let shim_script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then\n  \"{}\" capabilities | sed 's/\"target\": \"rust\"/\"target\": \"rustext\"/'\n  exit $?\nfi\nexec \"{}\" \"$@\"\n",
        real_bin.display(),
        real_bin.display(),
    );
    std::fs::write(&shim_path, shim_script).expect("write shim");
    std::fs::set_permissions(&shim_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod shim");

    let inherited_path = std::env::var("PATH").unwrap_or_default();
    format!("{}:{inherited_path}", dir.display())
}

#[test]
fn build_invalid_runtime_override_returns_structured_build_refusal() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping build refusal test: no `faber` binary found");
        return;
    };
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\nmain {\n    console.out ⇇ \"§\\n\"(42)\n}\n";
    let hir = prepare_hir(&faber, source);
    let dir = tempfile::tempdir().expect("tempdir");
    let missing_runtime = dir.path().join("no-such-runtime");

    let mut child = Command::new(plugin_bin())
        .arg("build")
        .env("FABER_RUNTIME_PATH", &missing_runtime)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn build");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(hir.as_bytes())
        .expect("write hir");
    let output = child.wait_with_output().expect("wait build");
    assert_eq!(output.status.code(), Some(69));
    let refusal: Value = serde_json::from_slice(&output.stderr).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["category"], "build");
    assert_eq!(refusal["issue"], "rust_runtime_not_found");
    assert_eq!(refusal["target"], "rust");
}

#[cfg(unix)]
#[test]
fn direct_cli_build_writes_executable_with_dash_o() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping direct CLI build test: no `faber` binary found");
        return;
    };
    let source = r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"
fn bound(signed x) → signed {
    console.err ⇇ "§\n"(x)
    return x
}
main {
    console.out ⇇ "§\n"(7 * 6)
    for reverse bound(1) ‥ bound(7) step bound(2) let i { console.out ⇇ "§\n"(i) }
    for range 5 … 1 let i { console.out ⇇ "§\n"(i) }
    for range 1 … 5 step 2 let i { console.out ⇇ "§\n"(i) }
    for reverse 2 … 2 let i { console.out ⇇ "§\n"(i) }
    for reverse 2 ‥ 2 let i { console.out ⇇ "§\n"(i) }
    console.out ⇇ "§\n"(reduce via sum reverse 1 ‥ 7 step 2)
    console.out ⇇ "§\n"(reduce via sum reverse 1 … 3)
    console.out ⇇ "§\n"(reduce via sum from 5 … 1)
}
"#;
    let hir = prepare_hir(&faber, source);
    let dir = tempfile::tempdir().expect("tempdir");
    let hir_path = dir.path().join("prog.hir.fab");
    let out_bin = dir.path().join("prog_bin");
    std::fs::write(&hir_path, &hir).expect("write hir");

    let build_out = Command::new(plugin_bin())
        .args([
            "build",
            hir_path.to_str().unwrap(),
            "-o",
            out_bin.to_str().unwrap(),
        ])
        .output()
        .expect("run faber-emit-rust build -o");
    assert!(
        build_out.status.success(),
        "direct build failed ({}): {}",
        build_out.status,
        String::from_utf8_lossy(&build_out.stderr)
    );
    assert!(out_bin.is_file(), "expected output binary");

    let run_out = Command::new(&out_bin)
        .output()
        .expect("run directly built binary");
    assert!(run_out.status.success());
    assert_eq!(run_out.stdout, b"42\n6\n4\n2\n1\n3\n5\n2\n12\n6\n0\n");
    assert_eq!(run_out.stderr, b"1\n7\n2\n");
}

#[cfg(unix)]
#[test]
fn faber_build_single_file_produces_runnable_native_binary() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping live single-file build test: no `faber` binary found");
        return;
    };

    let work = tempfile::tempdir().expect("work tempdir");
    let source_path = work.path().join("adder.fab");
    let out_dir = work.path().join("out");
    std::fs::write(
        &source_path,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         fn add(signed a, signed b) → signed {\n\
             return a + b\n\
         }\n\
         main {\n\
             print add(19, 23)\n\
         }\n",
    )
    .expect("write adder.fab");

    let shim_dir = tempfile::tempdir().expect("shim tempdir");
    let plugin_path = install_rustext_shim(shim_dir.path());

    let build_out = Command::new(&faber)
        .args([
            "build",
            "--target",
            "rustext",
            source_path.to_str().unwrap(),
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .env("PATH", &plugin_path)
        .output()
        .expect("run faber build --target rustext");
    assert!(
        build_out.status.success(),
        "faber build failed ({}): {}",
        build_out.status,
        String::from_utf8_lossy(&build_out.stderr)
    );

    let printed_path = String::from_utf8(build_out.stdout)
        .expect("utf-8 build output")
        .trim()
        .to_owned();
    let expected_bin = out_dir.join("adder");
    assert_eq!(PathBuf::from(&printed_path), expected_bin);
    assert!(
        expected_bin.is_file(),
        "expected binary at {}",
        expected_bin.display()
    );

    let run_out = Command::new(&expected_bin)
        .output()
        .expect("execute built native binary");
    assert!(
        run_out.status.success(),
        "built binary failed ({}): {}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert_eq!(
        String::from_utf8(run_out.stdout)
            .expect("utf-8 stdout")
            .trim(),
        "42"
    );
}

#[cfg(unix)]
#[test]
fn faber_build_multi_module_package_produces_runnable_native_binary() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping live package build test: no `faber` binary found");
        return;
    };

    let work = tempfile::tempdir().expect("work tempdir");
    let pkg = work.path().join("demo_pkg");
    let src = pkg.join("src");
    let out_dir = work.path().join("out");
    std::fs::create_dir_all(&src).expect("create src/");
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"demo_pkg\"\nversion = \"0.1.0\"\n\n\
         [build]\nkind = \"bin\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write faber.toml");
    std::fs::write(
        src.join("math.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         fn triple(signed n) → signed {\n\
             return n * 3\n\
         }\n",
    )
    .expect("write math.fab");
    std::fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"./math\" math\n\n\
         main {\n\
             print math.triple(14)\n\
         }\n",
    )
    .expect("write main.fab");

    let shim_dir = tempfile::tempdir().expect("shim tempdir");
    let plugin_path = install_rustext_shim(shim_dir.path());

    let build_out = Command::new(&faber)
        .args([
            "build",
            "--target",
            "rustext",
            pkg.to_str().unwrap(),
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .env("PATH", &plugin_path)
        .output()
        .expect("run faber build --target rustext on package");
    assert!(
        build_out.status.success(),
        "faber package build failed ({}): {}",
        build_out.status,
        String::from_utf8_lossy(&build_out.stderr)
    );

    let expected_bin = out_dir.join("demo_pkg");
    assert!(
        expected_bin.is_file(),
        "expected binary at {}",
        expected_bin.display()
    );

    let run_out = Command::new(&expected_bin)
        .output()
        .expect("execute built package binary");
    assert!(
        run_out.status.success(),
        "built package binary failed ({}): {}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert_eq!(
        String::from_utf8(run_out.stdout)
            .expect("utf-8 stdout")
            .trim(),
        "42"
    );
}

#[cfg(unix)]
#[test]
fn faber_build_entryless_library_package_produces_rlib() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping entryless library build test: no `faber` binary found");
        return;
    };

    let work = tempfile::tempdir().expect("work tempdir");
    let shim_dir = tempfile::tempdir().expect("shim tempdir");
    let plugin_path = install_rustext_shim(shim_dir.path());

    // 1. Runtime-free entryless library (direct `rustc --crate-type rlib` path)
    let pure_lib = work.path().join("purelib");
    std::fs::create_dir_all(pure_lib.join("src")).expect("create purelib/src");
    std::fs::write(
        pure_lib.join("faber.toml"),
        "[package]\nname = \"purelib\"\nversion = \"0.1.0\"\n\
         [library]\nprovider = \"purelib\"\n\
         [paths]\nsource = \"src\"\n\
         [build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .expect("write purelib faber.toml");
    std::fs::write(
        pure_lib.join("src/kit.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         module kit\n\
         @ public\n\
         fn value() → signed {\n\
             return 7\n\
         }\n",
    )
    .expect("write purelib kit.fab");

    let pure_out = work.path().join("out_pure");
    let status = Command::new(&faber)
        .args([
            "build",
            "--target",
            "rustext",
            pure_lib.to_str().unwrap(),
            "-o",
            pure_out.to_str().unwrap(),
        ])
        .env("PATH", &plugin_path)
        .output()
        .expect("run faber build on entryless pure library");
    assert!(
        status.status.success(),
        "entryless pure library build failed ({}): {}",
        status.status,
        String::from_utf8_lossy(&status.stderr)
    );
    let pure_rlib = pure_out.join("purelib.rlib");
    assert!(pure_rlib.is_file(), "expected {}", pure_rlib.display());
    let pure_bytes = std::fs::read(&pure_rlib).expect("read purelib.rlib");
    assert!(
        pure_bytes.starts_with(b"!<arch>\n"),
        "expected valid .rlib archive header"
    );

    // 2. Runtime-backed entryless library (Cargo `crate-type = ["rlib"]` path)
    let arith_lib = work.path().join("arithlib");
    std::fs::create_dir_all(arith_lib.join("src")).expect("create arithlib/src");
    std::fs::write(
        arith_lib.join("faber.toml"),
        "[package]\nname = \"arithlib\"\nversion = \"0.1.0\"\n\
         [library]\nprovider = \"arithlib\"\n\
         [paths]\nsource = \"src\"\n\
         [build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .expect("write arithlib faber.toml");
    std::fs::write(
        arith_lib.join("src/math.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         module math\n\
         @ public\n\
         fn add_one(signed x) → signed {\n\
             return x + 1\n\
         }\n",
    )
    .expect("write arithlib math.fab");

    let arith_out = work.path().join("out_arith");
    let status = Command::new(&faber)
        .args([
            "build",
            "--target",
            "rustext",
            arith_lib.to_str().unwrap(),
            "-o",
            arith_out.to_str().unwrap(),
        ])
        .env("PATH", &plugin_path)
        .output()
        .expect("run faber build on runtime-backed entryless library");
    assert!(
        status.status.success(),
        "entryless arith library build failed ({}): {}",
        status.status,
        String::from_utf8_lossy(&status.stderr)
    );
    let arith_rlib = arith_out.join("arithlib.rlib");
    assert!(arith_rlib.is_file(), "expected {}", arith_rlib.display());
    let arith_bytes = std::fs::read(&arith_rlib).expect("read arithlib.rlib");
    assert!(
        arith_bytes.starts_with(b"!<arch>\n"),
        "expected valid .rlib archive header"
    );
}

#[test]
fn build_and_run_discarded_none_and_empty_list_bindings() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping build regression test: no `faber` binary found");
        return;
    };

    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
                  import from \"norma:console\"\n\
                  main {\n\
                      mut signed ∪ none a ← null\n\
                      a ← null\n\
                      mut signed ∪ none b ← null\n\
                      b ← 1\n\
                      mut list<signed> xs ← []\n\
                      xs ← []\n\
                      mut string ∪ none s ← null\n\
                      s ← null\n\
                      let signed ∪ none ? ← null\n\
                      let _ ? ← null\n\
                      null\n\
                      let list<signed> ? ← []\n\
                      console.out ⇇ \"ok\\n\"\n\
                  }\n";
    let hir = prepare_hir(&faber, source);
    let dir = tempfile::tempdir().expect("tempdir for build test");
    let hir_path = dir.path().join("discarded.hir.fab");
    let bin_path = dir.path().join("discarded_bin");
    std::fs::write(&hir_path, &hir).expect("write hir");

    let build = Command::new(plugin_bin())
        .args([
            "build",
            hir_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .env(
            "FABER_EMIT_RUST_TARGET_DIR",
            dir.path().join("cargo-target"),
        )
        .output()
        .expect("run faber-emit-rust build");
    assert!(
        build.status.success(),
        "faber-emit-rust build failed ({}):\nstdout:\n{}\nstderr:\n{}",
        build.status,
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(bin_path.is_file(), "expected binary {}", bin_path.display());

    let run = Command::new(&bin_path)
        .output()
        .expect("execute built binary");
    assert!(
        run.status.success(),
        "built binary failed ({}): {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "ok\n");
}
