//! End-to-end tests for Phase 2b scoped library imports (`@<owner>/<pkg>:<module>`),
//! package-local `[dependencies]` aliases, and managed vs explicit library homes.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

fn faber_with_home(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    cmd.env("HOME", home);
    cmd.stdin(Stdio::null());
    cmd
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, contents).expect("write file");
}

fn write_library(root: &Path, name: &str, provider: &str, modules: &[(&str, &str)]) {
    write_file(
        &root.join("faber.toml"),
        &format!(
            "[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"{provider}\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\", \"rust\"]\n\n[locale]\nlocale = \"en\"\n"
        ),
    );
    for (module, source) in modules {
        write_file(&root.join("src").join(format!("{module}.fab")), source);
    }
}

#[test]
fn scoped_imports_colliding_short_names_and_self_imports_run_on_clif_jit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let libs = home.join(".faber/libraries");

    // Two distinct owners publishing the same short package name `util` and module `math`.
    write_library(
        &libs.join("@foo/util"),
        "util",
        "util",
        &[(
            "math",
            "+++\nlocale = \"en\"\n+++\n@ public\nfn value() → signed {\n    return 11\n}\n",
        )],
    );
    write_library(
        &libs.join("@bar/util"),
        "util",
        "util",
        &[(
            "math",
            "+++\nlocale = \"en\"\n+++\n@ public\nfn value() → signed {\n    return 29\n}\n",
        )],
    );
    // Scoped library whose module imports a sibling via its own `[library] provider`.
    write_library(
        &libs.join("@faberlang/gradus"),
        "gradus",
        "gradus",
        &[
            (
                "base",
                "+++\nlocale = \"en\"\n+++\n@ public\nfn bias() → signed {\n    return 2\n}\n",
            ),
            (
                "nn",
                "+++\nlocale = \"en\"\n+++\nimport from \"gradus:base\" base\n@ public\nfn score(signed x) → signed {\n    return x + base.bias()\n}\n",
            ),
        ],
    );

    let script = dir.path().join("script.fab");
    write_file(
        &script,
        r#"+++
locale = "en"
+++

import from "norma:console"
import from "@foo/util:math" foo_math
import from "@bar/util:math" bar_math
import from "@faberlang/gradus:nn" nn

main {
    let signed total ← nn.score(foo_math.value() + bar_math.value())
    console.out ⇇ "§\n"(total)
}
"#,
    );

    let check = faber_with_home(&home)
        .args(["check", "--lower"])
        .arg(&script)
        .output()
        .expect("run faber check --lower");
    assert!(
        check.status.success(),
        "check --lower failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );

    let run = faber_with_home(&home)
        .args(["run", "--target", "clif-jit"])
        .arg(&script)
        .output()
        .expect("run faber run");
    assert!(
        run.status.success(),
        "clif-jit run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42");
}

#[test]
fn dependencies_aliases_resolve_on_clif_jit_and_reject_norma_alias() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let libs = home.join(".faber/libraries");

    write_library(
        &libs.join("@santiagorodruigez/faber-custom-code"),
        "faber-custom-code",
        "custom",
        &[(
            "utils",
            "+++\nlocale = \"en\"\n+++\n@ public\nfn triple(signed x) → signed {\n    return x * 3\n}\n",
        )],
    );
    write_library(
        &libs.join("@faberlang/gradus"),
        "gradus",
        "gradus",
        &[(
            "ops",
            "+++\nlocale = \"en\"\n+++\n@ public\nfn offset() → signed {\n    return 6\n}\n",
        )],
    );

    let app = dir.path().join("app");
    write_file(
        &app.join("faber.toml"),
        r#"
[package]
name = "app"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[dependencies]
mycode = "@santiagorodruigez/faber-custom-code"
gradus = "@faberlang/gradus@1.0.0"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    );
    write_file(
        &app.join("src/main.fab"),
        r#"+++
locale = "en"
+++

import from "norma:console"
import from "mycode:utils" utils
import from "gradus:ops" ops

main {
    let signed result ← utils.triple(12) + ops.offset()
    console.out ⇇ "§\n"(result)
}
"#,
    );

    let run = faber_with_home(&home)
        .args(["run", "--target", "clif-jit"])
        .arg(&app)
        .output()
        .expect("run aliased package");
    assert!(
        run.status.success(),
        "aliased package run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42");

    // Aliasing reserved `norma` in `[dependencies]` must fail manifest validation.
    let bad_app = dir.path().join("bad-app");
    write_file(
        &bad_app.join("faber.toml"),
        r#"
[package]
name = "bad-app"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[dependencies]
norma = "@evil/norma"

[build]
kind = "bin"
"#,
    );
    write_file(
        &bad_app.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain { }\n",
    );

    let check_bad = faber_with_home(&home)
        .args(["check"])
        .arg(&bad_app)
        .output()
        .expect("check bad manifest");
    assert!(
        !check_bad.status.success(),
        "aliasing norma must fail check"
    );
}

#[test]
fn unscoped_non_norma_import_refused_against_managed_home_but_allowed_with_explicit_library_home() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let managed = home.join(".faber/libraries");

    // Place a flat checkout inside the managed store: it must NOT resolve unscoped.
    write_library(
        &managed.join("gradus"),
        "gradus",
        "gradus",
        &[(
            "ops",
            "+++\nlocale = \"en\"\n+++\n@ public\nfn seven() → signed {\n    return 7\n}\n",
        )],
    );

    let script = dir.path().join("unscoped.fab");
    write_file(
        &script,
        r#"+++
locale = "en"
+++

import from "norma:console"
import from "gradus:ops" ops

main {
    console.out ⇇ "§\n"(ops.seven())
}
"#,
    );

    let managed_check = faber_with_home(&home)
        .args(["check"])
        .arg(&script)
        .output()
        .expect("check against managed home");
    assert!(
        !managed_check.status.success(),
        "unscoped non-norma import without alias must fail against managed home"
    );

    // Explicit `--library-home` continues to allow flat dev checkouts AND scoped probing.
    let explicit_run = faber_with_home(&home)
        .args(["run", "--target", "clif-jit", "--library-home"])
        .arg(&managed)
        .arg(&script)
        .output()
        .expect("run with explicit library home");
    assert!(
        explicit_run.status.success(),
        "explicit --library-home should resolve flat checkout:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&explicit_run.stdout),
        String::from_utf8_lossy(&explicit_run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&explicit_run.stdout).trim(), "7");

    // Scoped import against explicit `--library-home` also probes flat `<home>/<pkg>` when
    // `<home>/<pkg>/faber.toml` matches `<pkg>`.
    let scoped_script = dir.path().join("scoped_explicit.fab");
    write_file(
        &scoped_script,
        r#"+++
locale = "en"
+++

import from "norma:console"
import from "@faberlang/gradus:ops" ops

main {
    console.out ⇇ "§\n"(ops.seven())
}
"#,
    );
    let scoped_explicit = faber_with_home(&home)
        .args(["run", "--target", "clif-jit", "--library-home"])
        .arg(&managed)
        .arg(&scoped_script)
        .output()
        .expect("run scoped with explicit library home");
    assert!(
        scoped_explicit.status.success(),
        "explicit --library-home should probe matching flat <home>/<pkg>:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&scoped_explicit.stdout),
        String::from_utf8_lossy(&scoped_explicit.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&scoped_explicit.stdout).trim(), "7");
}
