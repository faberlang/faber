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
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_multi_module_package_builds_and_runs() {
    // The regio shape: a sibling that declares `module geometry`, imported by
    // the entry with the default binding. The build must write the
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
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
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
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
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

/// A hand-edited owned record cannot aim cleanup outside the output root:
/// a planted parent symlink, a `..` walk, an absolute path, or a
/// Windows-drive-shaped name names nothing this build owns, while the
/// renamed unit's stale module still goes.
#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_cleanup_cannot_leave_the_output_root() {
    use std::os::unix::fs::symlink;

    let dir = test_temp_dir("python-cleanup-confined");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-confined"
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

    let (_, module_root) = build(&dir);
    assert!(module_root.join("planum.py").is_file());

    // Victims a rewritten record will try to name: one under a planted
    // parent symlink out of the root, one a `..` walk above it, one by
    // absolute path, and a drive-shaped in-root name no build writes.
    let outside = dir.join("outside");
    fs::create_dir_all(&outside).expect("outside dir");
    fs::write(outside.join("victim.py"), "# outside victim\n").expect("symlinked victim");
    let above_root = module_root.parent().unwrap().join("escape.py");
    fs::write(&above_root, "# escape victim\n").expect("escape victim");
    let absolute = dir.join("absolute-victim.py");
    fs::write(&absolute, "# absolute victim\n").expect("absolute victim");
    fs::write(module_root.join("C:\\victim.py"), "# drive-shaped name\n")
        .expect("drive-shaped victim");
    symlink(&outside, module_root.join("link")).expect("planted parent symlink");

    let record = serde_json::json!({
        "files": [
            "main.py",
            "planum.py",
            "link/victim.py",
            "../escape.py",
            absolute.display().to_string(),
            "C:\\victim.py",
        ]
    });
    fs::write(
        module_root.join(".faber-python-modules.json"),
        format!("{record}\n"),
    )
    .expect("rewrite record");

    // Rename the unit so `planum.py` is stale and cleanup runs.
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
        outside.join("victim.py").is_file(),
        "a symlinked parent must not aim cleanup outside the output root"
    );
    assert!(
        above_root.is_file(),
        "a `..` walk must not aim cleanup outside the output root"
    );
    assert!(
        absolute.is_file(),
        "an absolute record path must name nothing this build owns"
    );
    assert!(
        module_root.join("C:\\victim.py").is_file(),
        "a drive-shaped record name must name nothing this build owns"
    );
    assert!(
        !module_root.join("planum.py").exists(),
        "a renamed unit's stale module must still go"
    );
    assert!(module_root.join("planum2.py").is_file());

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

#[cfg(unix)]
#[test]
fn python_cleanup_rejects_a_symlinked_parent_even_when_file_target_is_inside() {
    use std::os::unix::fs::symlink;

    let dir = test_temp_dir("python-cleanup-parent-confinement");
    let root = dir.join("root");
    let outside = dir.join("outside");
    fs::create_dir_all(&root).expect("root");
    fs::create_dir_all(&outside).expect("outside");
    fs::write(root.join("inside.py"), "# owned\n").expect("inside target");
    symlink(&root, outside.join("victim.py")).expect("victim link to in-root file");
    symlink(&outside, root.join("link")).expect("parent link outside root");

    assert!(
        confined_owned_file(
            &fs::canonicalize(&root).expect("canonical root"),
            &root,
            "link/victim.py"
        )
        .is_none(),
        "cleanup must not unlink a name or prune a parent outside the output root"
    );
    assert!(outside.join("victim.py").is_symlink());
}

/// A recorded module name that has become a symlink unlinks the link and
/// never the file it points at: a stale `planum.py` repointed at a user's
/// `notes.txt` loses the link and `notes.txt` keeps its bytes, while a
/// stale name symlinked out of the output root still deletes nothing.
#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_cleanup_unlinks_a_symlinked_stale_name_never_its_target() {
    use std::os::unix::fs::symlink;

    let dir = test_temp_dir("python-cleanup-symlink");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-symlink"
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

    let (_, module_root) = build(&dir);
    assert!(module_root.join("planum.py").is_file());

    // A user file the build never wrote, with the stale module's name
    // repointed at it, plus a link aiming outside the root the record will
    // also name.
    fs::write(module_root.join("notes.txt"), "# user notes\n").expect("user notes");
    fs::remove_file(module_root.join("planum.py")).expect("drop stale module");
    symlink("notes.txt", module_root.join("planum.py")).expect("repoint stale name");
    let outside = dir.join("outside");
    fs::create_dir_all(&outside).expect("outside dir");
    fs::write(outside.join("keep.py"), "# outside target\n").expect("outside target");
    symlink(&outside.join("keep.py"), module_root.join("escaped.py")).expect("outside link");
    let record = serde_json::json!({
        "files": ["main.py", "planum.py", "escaped.py"]
    });
    fs::write(
        module_root.join(".faber-python-modules.json"),
        format!("{record}\n"),
    )
    .expect("rewrite record");

    // Rename the unit so `planum.py` is stale and cleanup runs.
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
        "a symlinked stale name must lose the link itself"
    );
    assert_eq!(
        fs::read_to_string(module_root.join("notes.txt")).expect("target bytes"),
        "# user notes\n",
        "cleanup must never delete the file a stale symlink points at"
    );
    assert!(
        fs::symlink_metadata(module_root.join("escaped.py"))
            .expect("outside link")
            .is_symlink(),
        "a link out of the output root deletes nothing, so the link stays"
    );
    assert!(
        outside.join("keep.py").is_file(),
        "a link out of the output root must not reach its target"
    );
    assert!(
        module_root.join("planum2.py").is_file(),
        "the renamed unit's module must land"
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

/// Colliding module names are refused by name, and nothing is written:
/// `main_.fab` sanitizes to the entry's own `main.py` (the writer emits
/// modules first and the entry last, so the sibling would be overwritten),
/// and `twin_.fab`/`_twin.fab` both sanitize to module `twin` (identifier
/// sanitization trims underscores), colliding before emission at the
/// identity the package graph keys on.
#[test]
fn python_package_refuses_colliding_module_names() {
    use super::super::test_support::{diagnostic_has_arg, diagnostic_has_id};
    use radix::module::diagnostics::DiagnosticId;

    let write_unit = |dir: &std::path::Path, name: &str, module: &str, fn_name: &str| {
        fs::write(
            dir.join(format!("src/{name}.fab")),
            format!(
                r#"
module {module}

@ public
fn {fn_name}(int x) → int {{
    return x + 1
}}
"#
            ),
        )
        .expect(name);
    };
    let build_package = |label: &str| {
        let dir = test_temp_dir(label);
        fs::create_dir_all(dir.join("src")).expect("src");
        fs::write(
            dir.join("faber.toml"),
            format!(
                r#"
[package]
name = "{label}"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#
            ),
        )
        .expect("manifest");
        dir
    };
    let build = |dir: &std::path::Path| {
        let layout = super::super::discover_build_layout(dir).expect("layout");
        let result = build_python_program(
            &Config::default().with_target(Target::HirPython),
            dir,
            &layout,
            std::path::Path::new("."),
            false,
            false,
            None,
            radix::services::DiagnosticMode::Normal,
        );
        (
            result.expect_err("colliding module names must be refused"),
            layout.cargo_target_dir.join("faber").join("python"),
        )
    };

    // The sibling that would be overwritten by the entry: `main_.fab`
    // sanitizes to `main`, the entry's own file name.
    let dir = build_package("python-entry-collision");
    write_unit(&dir, "main_", "geometry", "area");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./main_"

main {
    print geometry.area(4)
}
"#,
    )
    .expect("entry");
    let (error, module_root) = build(&dir);
    let entry_collision = error.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "package_python_module_collision")
            && diagnostic_has_arg(diag, "module", "main")
            && diagnostic_has_arg(diag, "file", "main.py")
    });
    assert!(
        entry_collision,
        "the sibling that writes the entry's main.py must be refused by name: {error:?}"
    );
    assert!(
        !module_root.join("main.py").exists(),
        "a refused package must write no entry"
    );

    // Two siblings that sanitize to one module identity: the collision is
    // refused where the graph keys on it, with both files named.
    let dir = build_package("python-twin-collision");
    write_unit(&dir, "twin_", "alpha", "one");
    write_unit(&dir, "_twin", "beta", "two");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./twin_"
import from "./_twin"

main {
    print alpha.one(1)
    print beta.two(1)
}
"#,
    )
    .expect("entry");
    let (error, module_root) = build(&dir);
    let twin_collision = error.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "package_module_name_collision")
            && diagnostic_has_arg(diag, "module", "twin")
            && error.iter().any(|other| {
                diagnostic_has_arg(
                    other,
                    "prior",
                    dir.join("src/_twin.fab").display().to_string(),
                )
            })
    });
    assert!(
        twin_collision,
        "two siblings that sanitize to one module must be refused by name, with both files named: {error:?}"
    );
    assert!(
        !module_root.join("twin.py").exists(),
        "a refused package must write no modules"
    );
}

/// A trap raised by a sibling uses the shared `FaberTrap` identity and is
/// reported by the entry's exit handler rather than escaping as a traceback.
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_package_reports_a_trap_raised_in_a_sibling() {
    let dir = test_temp_dir("python-cross-module-trap");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-cross-trap"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/lib.fab"),
        r#"
module libo

@ public
fn risk() {
    panic "sibling trap"
}
"#,
    )
    .expect("sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./lib"

main {
    do {
        libo.risk()
    }
    catch err {
        print "caught"
    }
}
"#,
    )
    .expect("entry");

    let (entry, module_root) = build(&dir);
    assert!(module_root.join("_faber_error.py").is_file());
    let run = Command::new("python3")
        .arg(&entry)
        .output()
        .expect("run python3");
    assert_eq!(
        run.status.code(),
        Some(70),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "");
    assert_eq!(
        String::from_utf8_lossy(&run.stderr),
        "abort: sibling trap\n"
    );
}

/// One `FaberError` identity crosses modules: a failure raised in a sibling
/// is caught by the entry's handler, because every unit imports the class
/// from the shared `_faber_error` module instead of defining its own.
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_package_catches_a_failure_raised_in_a_sibling() {
    let dir = test_temp_dir("python-cross-module-error");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-cross-error"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/lib.fab"),
        r#"
module libo

@ public
fn risk(int x) → int ⇥ string {
    if x ≻ 3 {
        throw "too big"
    }
    return x
}
"#,
    )
    .expect("sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./lib"

main {
    do {
        print libo.risk(5)
    }
    catch err {
        print "caught: §"(err)
    }
}
"#,
    )
    .expect("entry");

    let (entry, module_root) = build(&dir);
    let shared = module_root.join("_faber_error.py");
    assert!(
        shared.is_file(),
        "the shared FaberError module must be written"
    );
    let entry_code = fs::read_to_string(&entry).expect("entry code");
    assert!(
        entry_code.contains("from _faber_error import FaberError, FaberTrap, _faber_abort_class"),
        "the entry must import the shared class:\n{entry_code}"
    );
    assert!(
        !entry_code.contains("class FaberError"),
        "the entry must not define its own class:\n{entry_code}"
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
        "caught: too big\n",
        "a sibling failure must cross the module boundary into the handler"
    );
}

/// Registration spellings sanitize exactly as the import lines do: a sibling
/// named `enumerate.fab` is written `enumerate_.py` and every reference
/// spells `enumerate_.next`, never the raw `enumerate` (Python's builtin).
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_package_spells_sanitized_sibling_names() {
    let dir = test_temp_dir("python-sanitized-sibling");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-sanitized"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/enumerate.fab"),
        r#"
module enumerate

@ public
fn next(int x) → int {
    return x + 1
}
"#,
    )
    .expect("sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./enumerate"

main {
    print enumerate.next(41)
}
"#,
    )
    .expect("entry");

    let (entry, module_root) = build(&dir);
    assert!(module_root.join("enumerate_.py").is_file());
    let entry_code = fs::read_to_string(&entry).expect("entry code");
    assert!(
        entry_code.contains("enumerate_.next"),
        "references must spell the sanitized binding:\n{entry_code}"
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
    assert_eq!(String::from_utf8_lossy(&run.stdout), "42\n");
}

/// A renamed selective nominal keeps its alias: the import line binds
/// `Circle as Orb` and every constructor reference spells the alias, so the
/// generated package runs.
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_package_keeps_a_renamed_selective_nominal() {
    let dir = test_temp_dir("python-renamed-nominal");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-renamed"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/shapes.fab"),
        r#"
module shapes

@ public
class Circle {
    let int r
}
"#,
    )
    .expect("sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./shapes" const Circle as Orb

main {
    let Orb c ← _ { r = 2 }
    print c.r
}
"#,
    )
    .expect("entry");

    let (entry, _) = build(&dir);
    let entry_code = fs::read_to_string(&entry).expect("entry code");
    assert!(
        entry_code.contains("from shapes import Circle as Orb"),
        "the import line must bind the alias:\n{entry_code}"
    );
    assert!(
        entry_code.contains("Orb(r=2)"),
        "the constructor must spell the alias, not the member name:\n{entry_code}"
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
    assert_eq!(String::from_utf8_lossy(&run.stdout), "2\n");
}

/// A directory module (`sub/mod.fab`) is its directory's `__init__.py`, the
/// file `import sub` resolves; spelling it `sub.py` would shadow the `sub`
/// package directory its flat siblings need.
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_package_writes_a_directory_module_as_init() {
    let dir = test_temp_dir("python-directory-module");
    fs::create_dir_all(dir.join("src/sub")).expect("src/sub");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-dirmod"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/sub/mod.fab"),
        r#"
module libo

@ public
fn area(int w, int h) → int {
    return w * h
}
"#,
    )
    .expect("directory module");
    fs::write(
        dir.join("src/sub/thing.fab"),
        r#"
module thing

import from "./mod"

@ public
fn quad(int x) → int {
    return libo.area(x, x)
}
"#,
    )
    .expect("flat sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./sub/thing"
import from "./sub/mod"

main {
    print thing.quad(3)
    print libo.area(2, 5)
}
"#,
    )
    .expect("entry");

    let (entry, module_root) = build(&dir);
    assert!(
        module_root.join("sub/__init__.py").is_file(),
        "the directory module must be its directory's __init__.py"
    );
    assert!(
        !module_root.join("sub.py").exists(),
        "a flat sub.py would shadow the sub package directory"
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
        "9\n10\n",
        "the directory module and its flat sibling must both resolve"
    );
}

/// A non-entry unit at the source root (`main.fab` beside an entry spelled
/// `app.fab`) has no importable Python module name: assembly refuses it by
/// name instead of writing a root `__init__.py` no import line can reach
/// (the textual transform would even load the entry's own `main.py`).
#[test]
fn python_package_refuses_a_source_root_module() {
    use super::super::test_support::{diagnostic_has_arg, diagnostic_has_id};
    use radix::module::diagnostics::DiagnosticId;

    let dir = test_temp_dir("python-root-module");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-rootmod"
version = "0.1.0"

[paths]
source = "src"
entry = "app.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/main.fab"),
        r#"
module libo

@ public
fn area(int w, int h) → int {
    return w * h
}
"#,
    )
    .expect("root module");
    fs::write(
        dir.join("src/app.fab"),
        r#"
import from "./main"

main {
    print libo.area(2, 5)
}
"#,
    )
    .expect("entry");

    let layout = super::super::discover_build_layout(&dir).expect("layout");
    let error = build_python_program(
        &Config::default().with_target(Target::HirPython),
        &dir,
        &layout,
        std::path::Path::new("."),
        false,
        false,
        None,
        radix::services::DiagnosticMode::Normal,
    )
    .expect_err("a source-root module must be refused");
    assert!(
        error.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(diag, "issue", "package_python_root_module_unsupported")
                && diagnostic_has_arg(diag, "module", "__init__")
        }),
        "expected the named source-root refusal: {error:?}"
    );
}

/// A CLI entry works as a package: the entry module carries the CLI support
/// (argument class, parser, help) the single-file path emits, and running it
/// with an operand reaches the imported sibling.
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_package_builds_a_cli_entry() {
    let dir = test_temp_dir("python-cli-package");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-cli"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/greet.fab"),
        r#"
module greet

@ public
fn hello(string nomen) → string {
    return "salve §"(nomen)
}
"#,
    )
    .expect("sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./greet"

@ cli { name = "exemplum" }
@ version "0.1.0"
@ description "CLI package smoke"
@ operand { binding = nomen, name = "nomen", type = string, description = "who" }
main args args {
    print greet.hello(args.nomen)
}
"#,
    )
    .expect("entry");

    let (entry, _) = build(&dir);
    let entry_code = fs::read_to_string(&entry).expect("entry code");
    assert!(
        entry_code.contains("class CliArgs"),
        "the CLI argument class must be emitted:\n{entry_code}"
    );
    assert!(
        entry_code.contains("def parse_cli_args_or_exit"),
        "the CLI parser must be emitted:\n{entry_code}"
    );

    let run = Command::new("python3")
        .arg(&entry)
        .arg("Marcus")
        .output()
        .expect("run python3");
    assert!(
        run.status.success(),
        "python3 failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "salve Marcus\n",
        "the CLI operand must reach the imported sibling"
    );
}

#[test]
fn python_cli_package_uses_the_analyzed_modulus_route() {
    let dir = test_temp_dir("python-cli-word-route");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-cli-word-route"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/main.fab"),
        r#"
@ cli { name = "word-tool" }
main args args {
    let wrapping<u32> dividend ← 9
    let int quotient ← dividend / 2
    print quotient
}
"#,
    )
    .expect("entry");

    let (entry, _) = build(&dir);
    let entry_code = fs::read_to_string(entry).expect("entry code");
    assert!(
        entry_code.contains(r#"_faber_div(l_dividend, 2, "modulus")"#),
        "the CLI package must pass the analyzed word route to Python emission:\n{entry_code}"
    );
}

#[test]
fn python_package_applies_the_single_file_preflight() {
    // The leaf gate is part of the shared preflight: a unit the single-file
    // python compile refuses (`leaf_unsupported_on_target_not_yet`, the python
    // target
    // declares no leaves) must be refused by package assembly with the same
    // named issue, not reach backend emission and fail on some downstream
    // lowering shape.
    let dir = test_temp_dir("python-preflight-leaf");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-preflight-leaf"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/fs.fab"),
        r#"
module fslib

@ public
fn peek(string path) → string {
    return call 'solum:lege' (path) ↦ string
}
"#,
    )
    .expect("write sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./fs"

main {
    print fslib.peek("x.txt")
}
"#,
    )
    .expect("write entry");

    // The gate itself is proven on the single-file path; assembly must agree.
    let result = radix::program::emit::compile_package(
        &Config::default().with_target(Target::HirPython),
        &dir,
        &super::super::faber_emission_seams(),
    );
    assert!(
        result.output.is_none(),
        "a leaf the python target refuses must produce no output"
    );
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::PackageFeatureNotYet)
                && super::super::test_support::diagnostic_has_arg(
                    diag,
                    "issue",
                    "leaf_unsupported_on_target_not_yet",
                )
        }),
        "expected the named leaf-gate refusal, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
}

/// A sibling unit with no entry and no panic or assert still imports
/// `_faber_conv_trap` when its bodies wrap a conversion: generated code names
/// the helper even when no trap surface names the shared module, so a missing
/// import is a `NameError` at the first call.
#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn python_package_unit_with_conversions_imports_the_conv_trap_helper() {
    let dir = test_temp_dir("python-conv-trap-package");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "python-conv-trap"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/numerus.fab"),
        r#"
module numerus

@ public
fn parse(string s) → int {
    do {
        return s ↦ int
    } catch err {
        return 0
    }
}
"#,
    )
    .expect("sibling");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./numerus"

main async {
    print numerus.parse("42")
}
"#,
    )
    .expect("entry");

    let (entry, module_root) = build(&dir);
    let sibling_code = fs::read_to_string(module_root.join("numerus.py")).expect("sibling code");
    assert!(
        sibling_code.contains("from _faber_error import"),
        "the sibling imports through the shared module:\n{sibling_code}"
    );
    assert!(
        sibling_code.contains("_faber_conv_trap"),
        "the sibling must import the conv trap helper:\n{sibling_code}"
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
        "42\n",
        "package run mismatch: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}
