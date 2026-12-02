//! Swift package fold tests that need only the Swift backend.

use std::fs;
use std::path::Path;

use radix::module::Output;
use radix::module::codegen::Target;
use radix::module::driver::Config;

use super::faber_emission_seams;
use super::test_support::test_temp_dir;

fn product_fixture(case: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product")
        .join(case)
}

#[test]
fn swift_package_folds_the_two_product_cases_without_diagnostics() {
    let cases: [(&str, &[&str]); 2] = [
        (
            "private-nominal-same-name",
            &[
                "enum Position {",
                "enum Label {",
                "Position.room(8)",
                "class Session {",
                "static func room(_ p_context: Int) -> Int",
                "extension Position.Session: Equatable {",
            ],
        ),
        ("module-literal-text", &["enum Words {", "Words.LABEL"]),
    ];
    for (case, needles) in cases {
        let result = radix::program::emit::compile_package(
            &Config::default().with_target(Target::HirSwift),
            &product_fixture(case),
            &faber_emission_seams(),
        );
        assert!(
            result.success(),
            "{case}: expected Swift package fold to succeed: {:?}",
            result.diagnostics
        );
        assert!(
            result.diagnostics.is_empty(),
            "{case}: expected no diagnostics: {:?}",
            result.diagnostics
        );
        let Some(Output::Swift(output)) = result.output else {
            panic!("{case}: expected Swift output");
        };
        for needle in needles {
            assert!(
                output.code.contains(needle),
                "{case}: folded source must contain {needle:?}:\n{}",
                output.code
            );
        }
    }
}

#[test]
fn swift_package_refuses_flattened_namespace_collisions() {
    let dir = test_temp_dir("swift-namespace-collision");
    fs::create_dir_all(dir.join("src/a")).expect("src/a");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "swift-namespace-collision"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/a_b.fab"),
        "@ public\nfn one() → int {\n    return 1\n}\n",
    )
    .expect("flat module");
    fs::write(
        dir.join("src/a/b.fab"),
        "@ public\nfn two() → int {\n    return 2\n}\n",
    )
    .expect("nested module");
    fs::write(
        dir.join("src/main.fab"),
        r#"import from "./a_b" let flat
import from "./a/b" let nested

main {
    print flat.one()
    print nested.two()
}
"#,
    )
    .expect("entry");

    let result = radix::program::emit::compile_package(
        &Config::default().with_target(Target::HirSwift),
        &dir,
        &faber_emission_seams(),
    );
    assert!(
        result.output.is_none(),
        "a namespace collision emits nothing"
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::PackageSwiftMergeCollision)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "target" && arg.value == "swift")
        }),
        "expected package_swift_merge_collision: {:?}",
        result.diagnostics
    );
}

#[test]
fn swift_package_refuses_entry_declaration_namespace_collisions() {
    for (case, declaration) in [
        ("class", "class Words {\n    mut int value\n}"),
        ("alias", "type Words = int"),
    ] {
        let dir = test_temp_dir(&format!("swift-entry-collision-{case}"));
        fs::create_dir_all(dir.join("src")).expect("src");
        fs::write(
            dir.join("faber.toml"),
            "[package]\nname = \"swift-entry-collision\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
        ).expect("manifest");
        fs::write(
            dir.join("src/words.fab"),
            "@ public\nfn number() → int {\n    return 1\n}\n",
        )
        .expect("module");
        fs::write(dir.join("src/main.fab"), format!("import from \"./words\" let words\n\n{declaration}\n\nmain {{\n    print words.number()\n}}\n")).expect("entry");
        let result = radix::program::emit::compile_package(
            &Config::default().with_target(Target::HirSwift),
            &dir,
            &faber_emission_seams(),
        );
        assert!(result.output.is_none(), "{case}: collision emitted output");
        assert!(
            result.diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id
                    == Some(radix::module::diagnostics::DiagnosticId::PackageSwiftMergeCollision)
                    && diagnostic
                        .args
                        .iter()
                        .any(|arg| arg.name == "namespace" && arg.value == "Words")
            }),
            "{case}: expected collision: {:?}",
            result.diagnostics
        );
    }
}

fn build_runtime_module(dir: &Path) {
    let runtime =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/swift/Sources/FaberRuntime");
    let mut sources = fs::read_dir(&runtime)
        .expect("list Swift runtime sources")
        .map(|entry| entry.expect("read runtime source entry").path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "swift")
        })
        .collect::<Vec<_>>();
    sources.sort();
    let output = std::process::Command::new("swiftc")
        .args([
            "-parse-as-library",
            "-module-name",
            "FaberRuntime",
            "-emit-module",
            "-emit-module-path",
        ])
        .arg(dir.join("FaberRuntime.swiftmodule"))
        .args(["-static", "-emit-library", "-o"])
        .arg(dir.join("libFaberRuntime.a"))
        .args(sources)
        .output()
        .expect("run swiftc for FaberRuntime");
    assert!(
        output.status.success(),
        "runtime swiftc failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn compile_and_run(dir: &Path, case: &str, code: &str) -> (Option<i32>, String, String) {
    let source = dir.join(format!("{case}.swift"));
    let binary = dir.join(case);
    fs::write(&source, code).expect("write folded Swift");
    let compiled = std::process::Command::new("swiftc")
        .arg(&source)
        .arg("-I")
        .arg(dir)
        .arg("-L")
        .arg(dir)
        .arg("-lFaberRuntime")
        .arg("-o")
        .arg(&binary)
        .output()
        .expect("compile folded Swift");
    assert!(
        compiled.status.success(),
        "{case}: swiftc failed:\n{}\n{}\n--- source ---\n{code}",
        String::from_utf8_lossy(&compiled.stdout),
        String::from_utf8_lossy(&compiled.stderr)
    );
    let run = std::process::Command::new(&binary)
        .output()
        .expect("run folded Swift");
    (
        run.status.code(),
        String::from_utf8_lossy(&run.stdout).into_owned(),
        String::from_utf8_lossy(&run.stderr).into_owned(),
    )
}

#[test]
#[ignore = "toolchain test: spawns swiftc; run with scripta/toolchain-tests"]
fn swift_package_product_cases_build_and_run_under_swiftc() {
    if !std::process::Command::new("swiftc")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
    {
        eprintln!("swiftc not available; skipping Swift product run");
        return;
    }
    let dir = test_temp_dir("swift-product-run");
    build_runtime_module(dir.path());

    let expected: [(&str, &str); 2] = [
        ("private-nominal-same-name", "6\nhi!\nc\nfalse\n"),
        (
            "module-literal-text",
            "const ½ x² …\nliteral ﬁ x² …\ntemplate 2 …\nentry … x²\n",
        ),
    ];
    for (case, stdout) in expected {
        let result = radix::program::emit::compile_package(
            &Config::default().with_target(Target::HirSwift),
            &product_fixture(case),
            &faber_emission_seams(),
        );
        assert!(
            result.success(),
            "{case}: expected Swift package fold to succeed: {:?}",
            result.diagnostics
        );
        let Some(Output::Swift(output)) = result.output else {
            panic!("{case}: expected Swift output");
        };
        let (code, out, err) = compile_and_run(dir.path(), case, &output.code);
        assert_eq!(code, Some(0), "{case}: {err}\n{}", output.code);
        assert_eq!(out, stdout, "{case}: unexpected stdout");
    }
}
