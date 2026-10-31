//! Python package build tests: the module set the build writes and runs.

use std::fs;
use std::process::Command;

use super::super::test_support::test_temp_dir;
use super::*;
use radix::module::codegen::Target;
use radix::module::driver::Config;

/// Build `dir` for Python and return `(entry path, module root)`.
fn build(dir: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let layout = super::super::discover_build_layout(dir).expect("layout");
    let entry = build_python_program(
        &Config::default().with_target(Target::HirPython),
        dir,
        &layout,
        std::path::Path::new("."),
        false,
        false,
        None,
        radix::services::DiagnosticMode::Normal,
    )
    .expect("python package build");
    let module_root = layout.cargo_target_dir.join("faber").join("python");
    (entry, module_root)
}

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

/// Filenames and imports share one analyzed identity: a nested sibling is
/// `sub/thing.py` and every importer spells `sub.thing` (never the textual
/// `./sub/thing` transform), a selective import binds members through
/// `from … import`, and an aliased namespace import keeps its alias. The
/// entry runs and prints, proving the set is a working Python package.
#[test]
fn python_package_aligns_nested_selective_and_aliased_imports() {
    let dir = test_temp_dir("python-align-imports");
    fs::create_dir_all(dir.join("src/sub")).expect("src/sub");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-align"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/sub/peer.fab"),
        r#"
module peer

@ public
fn twice(int x) → int {
    return x * 2
}
"#,
    )
    .expect("nested peer");
    fs::write(
        dir.join("src/sub/thing.fab"),
        r#"
module thing

import from "./peer"

@ public
fn quad(int x) → int {
    return peer.twice(peer.twice(x))
}
"#,
    )
    .expect("nested sibling");
    fs::write(
        dir.join("src/shapes.fab"),
        r#"
module shapes

@ public
const int K = 7

@ public
fn area(int width, int height) → int {
    return width * height
}
"#,
    )
    .expect("flat sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./sub/thing"
import from "./shapes" shapes as sh
import from "./shapes" const K, area as surface

main {
    print thing.quad(3)
    print sh.K
    print K + surface(2, 5)
}
"#,
    )
    .expect("entry");

    let (entry, module_root) = build(&dir);
    assert_eq!(entry, module_root.join("main.py"));
    assert!(
        module_root.join("sub/thing.py").is_file(),
        "nested sibling must nest by its identity"
    );
    assert!(module_root.join("sub/peer.py").is_file());
    assert!(module_root.join("shapes.py").is_file());
    let thing_code = fs::read_to_string(module_root.join("sub/thing.py")).expect("thing code");
    assert!(
        thing_code.contains("import sub.peer as peer"),
        "a nested unit must import its peer through the analyzed identity:\n{thing_code}"
    );
    let entry_code = fs::read_to_string(&entry).expect("entry code");
    assert!(
        entry_code.contains("import sub.thing as thing"),
        "entry must import the nested sibling dotted:\n{entry_code}"
    );
    assert!(
        entry_code.contains("import shapes as sh"),
        "aliased namespace import must keep the alias:\n{entry_code}"
    );
    assert!(
        entry_code.contains("from shapes import K, area as surface"),
        "selective import must bind members with aliases:\n{entry_code}"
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
        "12\n7\n17\n",
        "package run mismatch: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Cleanup is owned: a rebuild deletes the files the previous build recorded
/// (a renamed unit cannot linger and shadow the new set), and never touches a
/// `.py` the record does not name — the output can be a user `--out-dir`.
#[test]
fn python_build_cleanup_removes_only_owned_files() {
    let dir = test_temp_dir("python-owned-cleanup");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-owned"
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
    .expect("first sibling");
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

    let (entry, module_root) = build(&dir);
    assert!(module_root.join("planum.py").is_file());
    // A user file the build never wrote, plus a user nested module.
    fs::write(module_root.join("user.py"), "# user file\n").expect("user file");
    fs::create_dir_all(module_root.join("userpkg")).expect("user pkg dir");
    fs::write(module_root.join("userpkg/__init__.py"), "").expect("user init");

    // Rename the unit: the next build must drop `planum.py` (recorded as
    // owned) but keep both user files.
    fs::rename(dir.join("src/planum.fab"), dir.join("src/planum2.fab")).expect("rename");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./planum2"

main {
    print geometry.area(3, 4)
}
"#,
    )
    .expect("entry again");
    let (entry, module_root) = build(&dir);
    assert!(
        !module_root.join("planum.py").exists(),
        "a renamed unit's stale module must go"
    );
    assert!(
        module_root.join("planum2.py").is_file(),
        "the renamed unit's module must land"
    );
    assert!(
        module_root.join("user.py").is_file(),
        "a user .py the build never recorded must survive"
    );
    assert!(
        module_root.join("userpkg/__init__.py").is_file(),
        "a user package directory must survive"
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
    assert_eq!(String::from_utf8_lossy(&run.stdout), "12\n");
}
