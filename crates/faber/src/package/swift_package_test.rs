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
            &["enum Position {", "enum Label {", "Position.room(8)"],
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
            diagnostic.code == Some("PKG001")
                && diagnostic.issue() == Some("package_swift_merge_collision")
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
                diagnostic.code == Some("PKG001")
                    && diagnostic.issue() == Some("package_swift_merge_collision")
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
