//! Subprocess checks for issue #2974: annotation-only imports and manifest-bound
//! graphics stage entry functions under `faber check --library-home`.
//!
//! Assertions match structured diagnostic labels (`WARN002:unused_import`,
//! `WARN003:unused_function`) rather than rendered prose.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const WARN_UNUSED_IMPORT: &str = "WARN002:unused_import";
const WARN_UNUSED_FUNCTION: &str = "WARN003:unused_function";

const LIB_MANIFEST: &str = "[package]\nname = \"triga\"\n[library]\nprovider = \"triga\"\n\
     [paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"wgsl-text\"]\n\
     [target.wgsl-text]\nbindings = \"bindings.toml\"\n";

const SHADER_CONTRACTS: &str = "@ public\n@ annotation { target = fn }\nclass Vertex {\n}\n\n\
     @ public\n@ annotation { target = fn }\nclass Fragment {\n}\n\n\
     @ public\n@ annotation { target = field }\nclass Position {\n}\n\n\
     @ public\n@ annotation { target = fn }\nclass Note {\n}\n";

const UNUSED_CONTRACTS: &str = "@ public\n@ annotation { target = fn }\nclass UnusedTag {\n}\n";

const BINDINGS: &str = "[annotations.\"triga:shader.Vertex\"]\nsymbol = \"vertex\"\n\n\
     [annotations.\"triga:shader.Fragment\"]\nsymbol = \"fragment\"\n\n\
     [annotations.\"triga:shader.Position\"]\nsymbol = \"builtin(position)\"\n";

fn write_library(home: &Path) {
    let lib = home.join("triga");
    fs::create_dir_all(lib.join("src")).expect("create library src");
    fs::write(lib.join("faber.toml"), LIB_MANIFEST).expect("write manifest");
    fs::write(lib.join("bindings.toml"), BINDINGS).expect("write bindings");
    fs::write(lib.join("src/shader.fab"), SHADER_CONTRACTS).expect("write shader contracts");
    fs::write(lib.join("src/unused.fab"), UNUSED_CONTRACTS).expect("write unused contracts");
}

fn run_check(home: &Path, file: &Path) -> (String, Option<i32>) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["check", "--no-diagnostics", "--library-home"])
        .arg(home)
        .arg(file)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber check");
    (
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
    )
}

#[test]
fn check_repro_annotation_only_import_and_stage_entry_produce_no_unused_warnings() {
    let home = TempDir::new("faber-check-annotation-stage", "repro");
    write_library(&home);
    let app = home.join("shader_app.fab");
    fs::write(
        &app,
        r#"+++ toml
locale = "en"

+++ faber
import from "triga:shader"

class UnlitVertex {
    @ Position
    mut vector<f32, size 4> clip
}

@ Vertex
fn unlit_vertex(vector<f32, size 3> position) → UnlitVertex {
    return UnlitVertex {clip = [position[0], position[1], position[2], 1.0] ↦ vector<f32, size 4>}
}

@ Fragment
fn unlit_fragment(vector<f32, size 3> color) → vector<f32, size 4> {
    return [color[0], color[1], color[2], 1.0] ↦ vector<f32, size 4>
}
"#,
    )
    .expect("write app");

    let (stderr, code) = run_check(&home, &app);
    assert_eq!(code, Some(0), "faber check failed:\n{stderr}");
    assert_eq!(
        stderr.matches(WARN_UNUSED_IMPORT).count(),
        0,
        "annotation-only import must not emit WARN002:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(WARN_UNUSED_FUNCTION).count(),
        0,
        "manifest-bound vertex/fragment entry functions must not emit WARN003:\n{stderr}"
    );
}

#[test]
fn check_still_warns_for_unused_import_and_non_stage_annotated_dead_functions() {
    let home = TempDir::new("faber-check-annotation-stage", "negatives");
    write_library(&home);
    let app = home.join("mixed_app.fab");
    fs::write(
        &app,
        r#"+++ toml
locale = "en"

+++ faber
import from "triga:shader"
import from "triga:unused"

class UnlitVertex {
    @ Position
    mut vector<f32, size 4> clip
}

@ Vertex
fn unlit_vertex(vector<f32, size 3> position) → UnlitVertex {
    return UnlitVertex {clip = [position[0], position[1], position[2], 1.0] ↦ vector<f32, size 4>}
}

@ Note
fn dead_noted_helper() → int {
    return 1
}

fn dead_plain_helper() → int {
    return 2
}
"#,
    )
    .expect("write app");

    let (stderr, code) = run_check(&home, &app);
    assert_eq!(code, Some(0), "faber check failed:\n{stderr}");
    assert_eq!(
        stderr.matches(WARN_UNUSED_IMPORT).count(),
        1,
        "only the truly unused import must emit WARN002:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(WARN_UNUSED_FUNCTION).count(),
        2,
        "non-stage annotated and ordinary unreferenced functions must still emit WARN003:\n{stderr}"
    );
}

#[test]
fn check_respects_active_target_and_does_not_clobber_stage_role_across_targets() {
    let home = TempDir::new("faber-check-annotation-stage", "multi-target");
    let lib = home.join("triga");
    fs::create_dir_all(lib.join("src")).expect("create library src");
    // `clif` sorts before `faber` in TOML table order; `clif` binds `Vertex`
    // to stage `"vertex"` while `faber` binds it to non-stage `"marker"`.
    // Both targets are compiled into the default `faber` binary.
    fs::write(
        lib.join("faber.toml"),
        "[package]\nname = \"triga\"\n[library]\nprovider = \"triga\"\n\
         [paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\", \"faber\"]\n\
         [target.clif]\nbindings = \"clif-bindings.toml\"\n\
         [target.faber]\nbindings = \"faber-bindings.toml\"\n",
    )
    .expect("write manifest");
    fs::write(
        lib.join("clif-bindings.toml"),
        "[annotations.\"triga:shader.Vertex\"]\nsymbol = \"vertex\"\n\n\
         [annotations.\"triga:shader.Position\"]\nsymbol = \"builtin(position)\"\n",
    )
    .expect("write clif bindings");
    fs::write(
        lib.join("faber-bindings.toml"),
        "[annotations.\"triga:shader.Vertex\"]\nsymbol = \"marker\"\n",
    )
    .expect("write faber bindings");
    fs::write(lib.join("src/shader.fab"), SHADER_CONTRACTS).expect("write shader contracts");

    let app = home.join("multi_target_app.fab");
    fs::write(
        &app,
        r#"+++ toml
locale = "en"

+++ faber
import from "triga:shader"

@ Vertex
fn unlit_vertex(int x) → int {
    return x
}
"#,
    )
    .expect("write app");

    // 1. Target-agnostic `faber check`: `faber` sorting after `clif` must NOT
    //    overwrite `clif`'s `"vertex"` stage role.
    let (agnostic_stderr, agnostic_code) = run_check(&home, &app);
    assert_eq!(
        agnostic_code,
        Some(0),
        "target-agnostic check failed:\n{agnostic_stderr}"
    );
    assert_eq!(
        agnostic_stderr.matches(WARN_UNUSED_IMPORT).count(),
        0,
        "target-agnostic check must mark annotation-only import used:\n{agnostic_stderr}"
    );
    assert_eq!(
        agnostic_stderr.matches(WARN_UNUSED_FUNCTION).count(),
        0,
        "target-agnostic check must not let faber non-stage binding clobber clif stage role:\n{agnostic_stderr}"
    );

    // 2. Explicit `--target faber`: `faber` binds `Vertex` to non-stage `"marker"`,
    //    so `unlit_vertex` is NOT a stage entry point under `faber` and MUST warn.
    let faber_output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args([
            "check",
            "--no-diagnostics",
            "--target",
            "faber",
            "--library-home",
        ])
        .arg(&home)
        .arg(&app)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber check --target faber");
    let faber_stderr = String::from_utf8_lossy(&faber_output.stderr);
    assert_eq!(
        faber_output.status.code(),
        Some(0),
        "explicit --target faber check failed:\n{faber_stderr}"
    );
    assert_eq!(
        faber_stderr.matches(WARN_UNUSED_IMPORT).count(),
        0,
        "annotation-only import is still used under --target faber:\n{faber_stderr}"
    );
    assert!(
        faber_stderr.contains(WARN_UNUSED_FUNCTION),
        "explicit --target faber must not inherit clif stage role and must emit WARN003:\n{faber_stderr}"
    );

    // 3. Explicit `--target clif`: `clif` binds `Vertex` to `"vertex"`,
    //    so `unlit_vertex` is a stage entry point and emits no WARN003.
    let clif_output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args([
            "check",
            "--no-diagnostics",
            "--target",
            "clif",
            "--library-home",
        ])
        .arg(&home)
        .arg(&app)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber check --target clif");
    let clif_stderr = String::from_utf8_lossy(&clif_output.stderr);
    assert_eq!(
        clif_stderr.matches(WARN_UNUSED_IMPORT).count(),
        0,
        "annotation-only import is used under --target clif:\n{clif_stderr}"
    );
    assert_eq!(
        clif_stderr.matches(WARN_UNUSED_FUNCTION).count(),
        0,
        "explicit --target clif must recognize stage binding and suppress WARN003:\n{clif_stderr}"
    );
}
