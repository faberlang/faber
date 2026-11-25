//! Subprocess check: `faber emit -t wgsl-text` reads a library package's
//! `[annotations]` table and emits manifest-bound vertex and fragment stages
//! with typed parameters and returns.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const MANIFEST: &str = "[package]\nname = \"zqstage\"\n[library]\nprovider = \"zqstage\"\n\
     [paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"wgsl-text\"]\n\
     [target.wgsl-text]\nbindings = \"bindings.toml\"\n";

const LIBRARY_SOURCE: &str = "@ public\n@ annotation { target = fn }\nclass Vertex {\n}\n\n\
     @ public\n@ annotation { target = fn }\nclass Fragment {\n}\n\n\
     @ public\n@ annotation { target = field }\nclass Position {\n}\n";

const BINDINGS: &str = "[annotations.\"zqstage:stage.Vertex\"]\nsymbol = \"vertex\"\n\n\
     [annotations.\"zqstage:stage.Fragment\"]\nsymbol = \"fragment\"\n\n\
     [annotations.\"zqstage:stage.Position\"]\nsymbol = \"builtin(position)\"\n";

const APP: &str = r#"+++
term = "zq-stage-contracts"
kind = "concept"
category = "library"
canonical = true
summary = "Manifest-bound vertex and fragment stages."
locale = "en"
+++

import from "zqstage:stage"

class VertexOut {
    @ Position
    mut vector<f32, size 4> clip
    mut vector<f32, size 3> color
}

@ Vertex
fn project(vector<f32, size 3> position, vector<f32, size 3> color) → VertexOut {
    let vector<f32, size 4> clip ← [position[0], position[1], position[2], 1.0] ↦ vector<f32, size 4>
    let VertexOut result ← { clip = clip, color = color } ∷ VertexOut
    return result
}

@ Fragment
fn shade(vector<f32, size 3> color) → vector<f32, size 4> {
    let vector<f32, size 4> result ← [color[0], color[1], color[2], 1.0] ↦ vector<f32, size 4>
    return result
}
"#;

/// Write library `zqstage` plus the app into a temp home and run the emit.
fn emit_wgsl(label: &str) -> (TempDir, Output) {
    let home = TempDir::new("faber-emit-wgsl-stage-contracts", label);
    let lib = home.join("zqstage");
    fs::create_dir_all(lib.join("src")).expect("library src");
    fs::write(lib.join("faber.toml"), MANIFEST).expect("manifest");
    fs::write(lib.join("bindings.toml"), BINDINGS).expect("bindings");
    fs::write(lib.join("src/stage.fab"), LIBRARY_SOURCE).expect("library source");
    let app = home.join("app.fab");
    fs::write(&app, APP).expect("app source");
    let output = run_emit(&home, &app);
    (home, output)
}

fn run_emit(home: &Path, app: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("emit")
        .arg("--library-home")
        .arg(home)
        .args(["-t", "wgsl-text"])
        .arg(app)
        .output()
        .expect("spawn faber emit")
}

fn naga_available() -> bool {
    std::process::Command::new("naga")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
}

/// Returns whether naga ran.
fn validate_wgsl_with_naga(source: &str) -> bool {
    if !naga_available() {
        eprintln!("naga not found on PATH; skipping stage-contracts WGSL validation");
        return false;
    }
    let dir = TempDir::new("faber-emit-wgsl-stage-contracts", "naga");
    let path = dir.join("stages.wgsl");
    fs::write(&path, source).expect("write temp wgsl");
    let validate = Command::new("naga").arg(&path).output().expect("run naga");
    assert!(
        validate.status.success(),
        "naga rejected stage-contract WGSL\nstdout:\n{}\nstderr:\n{}\nwgsl:\n{source}",
        String::from_utf8_lossy(&validate.stdout),
        String::from_utf8_lossy(&validate.stderr)
    );
    true
}

#[test]
fn faber_emit_wgsl_reads_library_stage_contracts() {
    let (_home, output) = emit_wgsl("bound");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "emit failed: {stderr}");
    for expected in [
        "@vertex",
        "@fragment",
        "@builtin(position) clip: vec4<f32>",
        "@location(0) color: vec3<f32>",
        "-> @location(0) vec4<f32>",
    ] {
        assert!(
            stdout.contains(expected),
            "emit output lacks `{expected}`:\n{stdout}"
        );
    }
    for param in ["position", "color"] {
        assert!(
            !stdout.contains(&format!("  var {param}:")),
            "a stage parameter must not be redeclared as a body local:\n{stdout}"
        );
    }
    let naga_ran = validate_wgsl_with_naga(&stdout);
    eprintln!("faber_emit_wgsl_reads_library_stage_contracts: naga ran = {naga_ran}");
}
