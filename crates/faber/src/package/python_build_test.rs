//! Python package build tests: the module set the build writes and runs.

use std::fs;
use std::process::Command;

use super::*;
use super::super::test_support::test_temp_dir;
use radix::module::codegen::Target;
use radix::module::driver::Config;

#[test]
fn python_multi_module_package_builds_and_runs() {
    // The regio shape: a sibling that declares `module geometry`, imported by
    // the entry with the default binding (D7.7). The build must write the
    // sibling module file plus the entry, the entry must import the sibling,
    // and running the entry with python3 prints the package's answer.
    let dir = test_temp_dir("python-multi-module");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-multi"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/planum.fab"),
        r#"
module geometry

@ public
fn area(int width, int height) → int {
    return width * height
}
"#,
    )
    .expect("sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./planum"

main {
    print geometry.area(3, 4)
}
"#,
    )
    .expect("entry");

    let layout = super::super::discover_build_layout(&dir).expect("layout");
    let entry = build_python_program(
        &Config::default().with_target(Target::HirPython),
        &dir,
        &layout,
        std::path::Path::new("."),
        false,
        false,
        None,
        radix::services::DiagnosticMode::Normal,
    )
    .expect("python package build");
    let module_root = layout.cargo_target_dir.join("faber").join("python");
    assert_eq!(entry, module_root.join("main.py"));
    let sibling = module_root.join("planum.py");
    assert!(
        sibling.is_file(),
        "sibling module missing: {}",
        sibling.display()
    );
    let entry_code = fs::read_to_string(&entry).expect("entry code");
    assert!(
        entry_code.contains("import planum as geometry"),
        "entry must import the sibling module:\n{entry_code}"
    );

    let run = Command::new("python3")
        .arg(&entry)
        .output()
        .expect("run python3");
    assert!(
        run.status.success(),
        "python3 failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "12\n",
        "package run mismatch: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}
