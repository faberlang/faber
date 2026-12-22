//! Build emitted Go in an isolated module with the bundled runtime.
use std::{fs, process::Command};

pub fn build(code: &str) -> Result<Vec<u8>, String> {
    build_modules(code, &[])
}

pub fn build_modules(entry_code: &str, modules: &[(String, String)]) -> Result<Vec<u8>, String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let runtime = dir.path().join("faber_rt");
    fs::create_dir(&runtime).map_err(|e| e.to_string())?;
    for (name, contents) in crate::runtime_files::FILES {
        fs::write(runtime.join(name), contents).map_err(|e| e.to_string())?;
    }
    fs::write(dir.path().join("main.go"), entry_code).map_err(|e| e.to_string())?;
    for (name, code) in modules {
        fs::write(dir.path().join(name), code).map_err(|e| e.to_string())?;
    }
    fs::write(
        dir.path().join("go.mod"),
        "module faber/generated\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => ./faber_rt\n",
    )
    .map_err(|e| e.to_string())?;
    let output = Command::new("go")
        .args(["build", "-o", "artifact", "."])
        .current_dir(dir.path())
        .env("GOWORK", "off")
        .env("GOPROXY", "off")
        .env("GOTOOLCHAIN", "local")
        .output()
        .map_err(|e| format!("failed to start Go toolchain: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "Go build failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    fs::read(dir.path().join("artifact")).map_err(|e| e.to_string())
}
