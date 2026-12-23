use crate::document::{EmitError, emit_swift_document};
use crate::package::emit_swift_package_dir;
use std::path::Path;
use std::process::Command;

#[derive(Debug)]
pub enum BuildError {
    Emit(EmitError),
    RuntimeNotFound(String),
    ToolchainUnavailable(String),
    CompileFailed(String),
    Io(String),
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BuildKind {
    Binary,
}
pub struct Artifact {
    pub bytes: Vec<u8>,
    pub kind: BuildKind,
}

const RUNTIME: &[(&str, &str)] = &[
    (
        "Clock.swift",
        include_str!("../runtime/Sources/FaberRuntime/Clock.swift"),
    ),
    (
        "Console.swift",
        include_str!("../runtime/Sources/FaberRuntime/Console.swift"),
    ),
    (
        "ErrorFormatting.swift",
        include_str!("../runtime/Sources/FaberRuntime/ErrorFormatting.swift"),
    ),
    (
        "FaberRef.swift",
        include_str!("../runtime/Sources/FaberRuntime/FaberRef.swift"),
    ),
    (
        "FaberRuntimeError.swift",
        include_str!("../runtime/Sources/FaberRuntime/FaberRuntimeError.swift"),
    ),
    (
        "LaneLaunch.swift",
        include_str!("../runtime/Sources/FaberRuntime/LaneLaunch.swift"),
    ),
    (
        "Magnus.swift",
        include_str!("../runtime/Sources/FaberRuntime/Magnus.swift"),
    ),
    (
        "Matrix.swift",
        include_str!("../runtime/Sources/FaberRuntime/Matrix.swift"),
    ),
    (
        "Regex.swift",
        include_str!("../runtime/Sources/FaberRuntime/Regex.swift"),
    ),
    (
        "RegexPatternScanner.swift",
        include_str!("../runtime/Sources/FaberRuntime/RegexPatternScanner.swift"),
    ),
    (
        "Sermo.swift",
        include_str!("../runtime/Sources/FaberRuntime/Sermo.swift"),
    ),
    (
        "Tensor.swift",
        include_str!("../runtime/Sources/FaberRuntime/Tensor.swift"),
    ),
    (
        "ValueHelpers.swift",
        include_str!("../runtime/Sources/FaberRuntime/ValueHelpers.swift"),
    ),
];

pub fn build_swift_document(input: &str) -> Result<Artifact, BuildError> {
    build(emit_swift_document(input).map_err(BuildError::Emit)?.code)
}
pub fn build_swift_loaded_unit(
    unit: &radix_hir_fhir::loaded::LoadedUnit,
) -> Result<Artifact, BuildError> {
    let code = crate::loaded_adapter::emit_loaded_unit(
        unit,
        &crate::loaded_adapter::EmitOptions::default(),
    )
    .map_err(crate::document::EmitError::from)
    .map_err(BuildError::Emit)?
    .code;
    build(code)
}
pub fn build_swift_package_dir(path: &Path) -> Result<Artifact, BuildError> {
    build(emit_swift_package_dir(path).map_err(BuildError::Emit)?.code)
}
pub fn build_swift_package_units(
    package: &radix_hir_fhir::emitter_package::EmitterPackage,
    units: &[radix_hir_fhir::loaded::LoadedUnit],
) -> Result<Artifact, BuildError> {
    let code = crate::package::emit_swift_package_units_with_options(
        package,
        units,
        &crate::loaded_adapter::EmitOptions::default(),
    )
    .map_err(BuildError::Emit)?
    .code;
    build(code)
}
fn build(code: String) -> Result<Artifact, BuildError> {
    let dir = tempfile::tempdir().map_err(|e| BuildError::Io(e.to_string()))?;
    let root = dir.path();
    let mut files = Vec::new();
    for (name, contents) in RUNTIME {
        let path = root.join(name);
        std::fs::write(&path, contents).map_err(|e| BuildError::Io(e.to_string()))?;
        files.push(path);
    }
    let mut cmd = Command::new("swiftc");
    target(&mut cmd);
    cmd.args([
        "-parse-as-library",
        "-module-name",
        "FaberRuntime",
        "-emit-module",
        "-emit-module-path",
    ])
    .arg(root.join("FaberRuntime.swiftmodule"))
    .args(["-static", "-emit-library", "-o"])
    .arg(root.join("libFaberRuntime.a"))
    .args(&files);
    run(&mut cmd)?;
    let source = root.join("program.swift");
    std::fs::write(&source, code).map_err(|e| BuildError::Io(e.to_string()))?;
    let artifact = root.join("program");
    let mut cmd = Command::new("swiftc");
    target(&mut cmd);
    cmd.arg(source)
        .arg("-o")
        .arg(&artifact)
        .arg("-I")
        .arg(root)
        .arg("-L")
        .arg(root)
        .arg("-lFaberRuntime");
    run(&mut cmd)?;
    Ok(Artifact {
        bytes: std::fs::read(artifact).map_err(|e| BuildError::Io(e.to_string()))?,
        kind: BuildKind::Binary,
    })
}
fn run(cmd: &mut Command) -> Result<(), BuildError> {
    let out = cmd.output().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            BuildError::ToolchainUnavailable(e.to_string())
        } else {
            BuildError::Io(e.to_string())
        }
    })?;
    if out.status.success() {
        Ok(())
    } else {
        Err(BuildError::CompileFailed(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }
}
fn target(cmd: &mut Command) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    cmd.args(["-target", "arm64-apple-macos15.0"]);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    cmd.args(["-target", "x86_64-apple-macos15.0"]);
    let _ = cmd;
}
