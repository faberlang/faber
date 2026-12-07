//! Package compilation and Go execution of the import reference cases.

use radix_module::{Output, codegen::Target};
use std::{fs, process::Command};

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
