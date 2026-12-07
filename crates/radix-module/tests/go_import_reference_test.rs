//! Package compilation and Go execution of the import reference cases.

use radix_module::{Output, codegen::Target};
use std::{fs, process::Command};

/// Emit a reference fixture as a Go package without spawning Go.
///
/// Returns the entry source and its sibling units `(file name, source)`.
fn emit_go_units(rel: &str) -> (String, Vec<(String, String)>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    let (config, _) = faber_cli::package::config_with_locale(Target::HirGo, &path, None, None).unwrap();
    let result =
        radix_program::emit::compile_package_result(&config, &path, &faber_cli::package::faber_emission_seams());
    let errors: Vec<_> = result
        .compile_result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.code.clone())
        .collect();
    assert!(errors.is_empty(), "{rel}: {errors:?}");
    let Some(Output::Go(go)) = result.compile_result.output else {
        panic!("{rel}: package emission produced no Go entry")
    };
    (go.code, result.go_modules)
}

/// The unit that defines a provider symbol, matched on a plain `func name(` or
/// a generic `func name[T any](` signature.
fn defining_unit<'a>(entry: &'a str, modules: &'a [(String, String)], symbol: &str) -> Option<&'a str> {
    let plain = format!("func {symbol}(");
    let generic = format!("func {symbol}[");
    std::iter::once(("entry", entry))
        .chain(
            modules
                .iter()
                .map(|(name, code)| (name.as_str(), code.as_str())),
        )
        .find_map(|(name, code)| (code.contains(&plain) || code.contains(&generic)).then_some(name))
}

fn module_source<'a>(modules: &'a [(String, String)], name: &str) -> &'a str {
    modules
        .iter()
        .find(|(file, _)| file == name)
        .map(|(_, code)| code.as_str())
        .unwrap_or_else(|| {
            panic!(
                "missing module {name}: {:?}",
                modules.iter().map(|(file, _)| file).collect::<Vec<_>>()
            )
        })
}

fn assert_fs_providers(entry: &str, modules: &[(String, String)], read: &str) {
    for (binding, symbol, unit) in [
        ("Temp_dir: norma_fs__temp_dir", "norma_fs__temp_dir", "norma_fs.go"),
        ("Pid: norma_process__pid", "norma_process__pid", "norma_process.go"),
        ("Write_file: norma_fs__write_file", "norma_fs__write_file", "norma_fs.go"),
    ] {
        assert!(entry.contains(binding), "missing {binding}: {entry}");
        assert_eq!(defining_unit(entry, modules, symbol), Some(unit));
    }
    assert!(entry.contains("charta.Write_file(l_textPath,"), "write call: {entry}");
    let call = format!(
        "l_body := func() string {{ v, err := {read}[string](l_textPath); if err != nil {{ panic(rt.TrapFailUnhandled(err.Error())) }}; return v }}()"
    );
    assert!(entry.contains(&call), "read result and error handling: {entry}");
    assert_eq!(defining_unit(entry, modules, read), Some("norma_fs.go"));
    let fs = module_source(modules, "norma_fs.go");
    let signature = format!("func {read}[T any](p_path string) (T, error)");
    let body = fs
        .split_once(&signature)
        .expect("generic read definition")
        .1;
    let body = body.split_once("\nfunc ").map_or(body, |(body, _)| body);
    assert!(body.contains("rt.SermoReadAsResult[T](&sermo)"), "read operation: {body}");
    assert!(body.contains("if err != nil { return value, any(norma_fs__io_fault_from(rt.SermoFaultRecord(err))).(error) }; return value, nil"), "read IoFault path: {body}");
}

/// The filesystem, `instans`, and inferred-`text` fixtures reach their provider
/// definitions through package emission, with the awaited read keeping its
/// concrete type argument and `IoFault` path.
#[test]
fn go_11277_package_emission() {
    let (entry, modules) = emit_go_units("corpus/reference/concept/async-fs-leget/async-solum-leget.fab");
    assert_fs_providers(&entry, &modules, "norma_fs__read_file_async");
    assert!(entry.contains("var charta = struct {"), "charta binding: {entry}");
    assert!(entry.contains("Temp_dir: norma_fs__temp_dir"), "charta temp_dir reference");
    assert_eq!(defining_unit(&entry, &modules, "norma_fs__temp_dir"), Some("norma_fs.go"));
    assert!(entry.contains("Pid: norma_process__pid"), "process pid reference");
    assert_eq!(defining_unit(&entry, &modules, "norma_process__pid"), Some("norma_process.go"));
    assert!(
        entry.contains("l_body := func() string { v, err := norma_fs__read_file_async[string](l_textPath)"),
        "awaited generic read with its concrete type argument: {entry}"
    );
    assert_eq!(
        defining_unit(&entry, &modules, "norma_fs__read_file_async"),
        Some("norma_fs.go")
    );
    assert!(entry.contains("Io_fault_from func(p_raw any) IoFault"), "IoFault carrier");
    let fs = module_source(&modules, "norma_fs.go");
    assert!(
        fs.contains("func norma_fs__read_file_async[T any](p_path string) (T, error)"),
        "generic provider definition"
    );

    let (entry, modules) = emit_go_units("corpus/reference/concept/fs-lege-carpe-hauri/solum-lege-generic.fab");
    assert_fs_providers(&entry, &modules, "norma_fs__read_file");
    assert!(
        entry.contains("l_body := func() string { v, err := norma_fs__read_file[string](l_textPath)"),
        "awaited generic read with its concrete type argument: {entry}"
    );
    assert_eq!(defining_unit(&entry, &modules, "norma_fs__read_file"), Some("norma_fs.go"));
    assert!(entry.contains("Io_fault_from func(p_raw any) IoFault"), "IoFault carrier");
    assert!(
        entry.contains("rt.SermoOpen(\"solum:carpe\")") && entry.contains("rt.SermoOpen(\"solum:hauri\")"),
        "shape-specific reads stay on their own routes: {entry}"
    );
    assert!(
        module_source(&modules, "norma_fs.go").contains("func norma_fs__read_file[T any](p_path string) (T, error)"),
        "generic provider definition"
    );

    let (entry, modules) = emit_go_units("corpus/reference/keyword/instans/instans.fab");
    assert!(entry.contains("var tempus = struct {"), "tempus binding: {entry}");
    assert!(entry.contains("Now: norma_time__now"), "tempus now reference");
    assert_eq!(defining_unit(&entry, &modules, "norma_time__now"), Some("norma_time.go"));
    assert!(
        entry.contains("l_nanos := func() time.Time { v, err := tempus.Now()"),
        "now call and its binding: {entry}"
    );
    let time = module_source(&modules, "norma_time.go");
    assert!(
        time.contains("func norma_time__now() (time.Time, error)"),
        "provider definition"
    );
    assert!(
        time.contains("rt.SermoOpen(\"tempus:nunc\")"),
        "provider stays on the norma:time instant route"
    );

    let (entry, modules) = emit_go_units("corpus/reference/keyword/importa/default-minimal.fab");
    assert!(entry.contains("var text = struct {"), "inferred text binding: {entry}");
    assert!(entry.contains("Reverse: norma_text__reverse"), "text reverse reference");
    assert_eq!(defining_unit(&entry, &modules, "norma_text__reverse"), Some("norma_text.go"));
    assert!(
        entry.contains("text.Reverse(\"importa-minimal\")"),
        "binding call site: {entry}"
    );
    assert!(
        module_source(&modules, "norma_text.go").contains("func norma_text__reverse(p_s string) string"),
        "provider definition"
    );
}

#[test]
fn go_import_reference_packages_run() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/importa")
        .canonicalize()
        .unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    for (name, expected) in [
        ("alias", "hi a! 7\n"),
        ("default-minimal", "laminim-atropmi\n"),
        ("importa", "Salve, Marcus!\n"),
        ("imported-constant-projection", "3\n"),
        ("imported-failable-record-call", "3\nnegative\n"),
        ("imported-record-return", "12.0\n"),
        ("wildcard", "hi w!\n"),
    ] {
        let path = root.join(format!("{name}.fab"));
        let (config, _) = faber_cli::package::config_with_locale(Target::HirGo, &path, None, None).unwrap();
        let result =
            radix_program::emit::compile_package_result(&config, &path, &faber_cli::package::faber_emission_seams());
        let Some(Output::Go(entry)) = result.compile_result.output else {
            panic!("{name}: {:?}", result.compile_result.diagnostics);
        };
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("go.mod"),
            format!(
                "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
                runtime.display()
            ),
        )
        .unwrap();
        fs::write(dir.path().join("main.go"), entry.code).unwrap();
        for (file, code) in result.go_modules {
            fs::write(dir.path().join(file), code).unwrap();
        }
        let output = Command::new("go")
            .args(["run", "."])
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected, "{name}");
    }
}

#[test]
fn go_norma_text_wide_ranges_execute() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    fs::write(
        &path,
        r#"+++
locale = "en"
+++
import from "norma:text"
main {
    print text.count("hé hé", "hé")
    print text.split_n("α--β--γ", "--", 3)
    print text.split_n("a", "long", 2)
}
"#,
    )
    .unwrap();
    let (config, _) = faber_cli::package::config_with_locale(Target::HirGo, &path, None, None).unwrap();
    let result =
        radix_program::emit::compile_package_result(&config, &path, &faber_cli::package::faber_emission_seams());
    let Some(Output::Go(entry)) = result.compile_result.output else {
        panic!("{:?}", result.compile_result.diagnostics)
    };
    let out = tempfile::tempdir().unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    fs::write(
        out.path().join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    fs::write(out.path().join("main.go"), entry.code).unwrap();
    for (file, code) in result.go_modules {
        fs::write(out.path().join(file), code).unwrap();
    }
    let output = Command::new("go")
        .args(["run", "."])
        .current_dir(out.path())
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(String::from_utf8_lossy(&output.stdout), "2\n[\"α\", \"β\", \"γ\"]\n[\"a\"]\n");
}

#[test]
fn go_import_reference_rejects_keep_diagnostics() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/keyword/importa");
    for (name, expected) in [
        ("import-missing-member-reject", "E0538"),
        ("private-reject", "E0568"),
        ("selective-missing-reject", "E0578"),
    ] {
        let path = root.join(format!("{name}.fab"));
        let (config, _) = faber_cli::package::config_with_locale(Target::HirGo, &path, None, None).unwrap();
        let result =
            radix_program::emit::compile_package_result(&config, &path, &faber_cli::package::faber_emission_seams());
        let codes: Vec<_> = result
            .compile_result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.code.as_deref())
            .collect();
        assert_eq!(codes, [expected], "{name}");
        assert!(result.compile_result.output.is_none(), "{name}: emitted output");
    }
}
