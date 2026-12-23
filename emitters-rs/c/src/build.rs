//! Native C compilation and linking for single-file documents and multi-module packages.

use crate::document::{EmitError, emit_c_document};
use crate::package::{CPackageUnitSource, emit_c_package_dir};
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Host C compiler drivers in preference order.
const COMPILERS: [&str; 3] = ["cc", "gcc", "clang"];

/// Embedded header-only C runtime sources extracted into the build directory.
const RUNTIME: &[(&str, &[u8])] = &[
    ("faber.h", include_bytes!("../runtime/c/faber.h")),
    (
        "faber_arena_text.inc",
        include_bytes!("../runtime/c/faber_arena_text.inc"),
    ),
    (
        "faber_conversions.inc",
        include_bytes!("../runtime/c/faber_conversions.inc"),
    ),
    (
        "faber_decimal.inc",
        include_bytes!("../runtime/c/faber_decimal.inc"),
    ),
    (
        "faber_elementwise.inc",
        include_bytes!("../runtime/c/faber_elementwise.inc"),
    ),
    (
        "faber_exact.inc",
        include_bytes!("../runtime/c/faber_exact.inc"),
    ),
    (
        "faber_faults.inc",
        include_bytes!("../runtime/c/faber_faults.inc"),
    ),
    (
        "faber_floats.inc",
        include_bytes!("../runtime/c/faber_floats.inc"),
    ),
    (
        "faber_grid_reduce.h",
        include_bytes!("../runtime/c/faber_grid_reduce.h"),
    ),
    (
        "faber_lane_launch.h",
        include_bytes!("../runtime/c/faber_lane_launch.h"),
    ),
    (
        "faber_list_ops.inc",
        include_bytes!("../runtime/c/faber_list_ops.inc"),
    ),
    (
        "faber_lists.inc",
        include_bytes!("../runtime/c/faber_lists.inc"),
    ),
    (
        "faber_magnus.h",
        include_bytes!("../runtime/c/faber_magnus.h"),
    ),
    (
        "faber_regex.h",
        include_bytes!("../runtime/c/faber_regex.h"),
    ),
    (
        "faber_tensor.inc",
        include_bytes!("../runtime/c/faber_tensor.inc"),
    ),
    (
        "faber_text_ops.inc",
        include_bytes!("../runtime/c/faber_text_ops.inc"),
    ),
    (
        "faber_traps.inc",
        include_bytes!("../runtime/c/faber_traps.inc"),
    ),
];

/// Compiled executable artifact bytes.
#[derive(Debug, Clone)]
pub struct BuiltArtifact {
    pub bytes: Vec<u8>,
}

/// Failure modes for building a C program or package.
#[derive(Debug)]
pub enum BuildError {
    /// Document/HIR decoding or C codegen failed.
    Emit(EmitError),
    /// No host C compiler (`cc`, `gcc`, `clang`) was found on `PATH`.
    ToolchainUnavailable(String),
    /// Compiling one C translation unit failed.
    CompileFailed(String),
    /// Linking compiled object files failed.
    LinkFailed(String),
    /// Temporary workspace or artifact I/O failed.
    Io(String),
}

impl From<EmitError> for BuildError {
    fn from(err: EmitError) -> Self {
        Self::Emit(err)
    }
}

/// Emit and compile one single-file `+++ sexp hir` document into a native executable.
///
/// # Errors
///
/// Returns `BuildError` if emission, compiler lookup, compilation, or I/O fails.
pub fn build_c_document(input: &str) -> Result<BuiltArtifact, BuildError> {
    let emitted = emit_c_document(input)?;
    compile_single_c_unit(emitted.code)
}

/// Emit and compile an already-decoded [`radix_hir_fhir::loaded::LoadedUnit`] into a native executable.
///
/// # Errors
///
/// Returns `BuildError` if emission, compiler lookup, compilation, or I/O fails.
pub fn build_c_loaded_unit(
    unit: &radix_hir_fhir::loaded::LoadedUnit,
) -> Result<BuiltArtifact, BuildError> {
    let emitted = crate::document::emit_c_loaded_unit(unit)?;
    compile_single_c_unit(emitted.code)
}

fn compile_single_c_unit(code: String) -> Result<BuiltArtifact, BuildError> {
    let unit = CPackageUnitSource {
        file: "main.c".to_owned(),
        source: "main.fab".to_owned(),
        is_entry: true,
        code,
    };
    compile_and_link_units(&[unit])
}

/// Emit, compile, and link all translation units in an `EmitterPackage` directory.
///
/// # Errors
///
/// Returns `BuildError` if package emission, compiler lookup, compilation, linking,
/// or I/O fails.
pub fn build_c_package_dir(dir: &Path) -> Result<BuiltArtifact, BuildError> {
    let emitted = emit_c_package_dir(dir)?;
    compile_and_link_units(&emitted.units)
}

/// Emit, compile, and link an already-decoded `EmitterPackage` and its `LoadedUnit`s.
///
/// # Errors
///
/// Returns `BuildError` if package emission, compiler lookup, compilation, linking,
/// or I/O fails.
pub fn build_c_emitter_package(
    package: &radix_hir_fhir::emitter_package::EmitterPackage,
    units: &[radix_hir_fhir::loaded::LoadedUnit],
) -> Result<BuiltArtifact, BuildError> {
    let emitted = crate::package::emit_c_package(package, units)?;
    compile_and_link_units(&emitted.units)
}

fn find_compiler() -> Result<PathBuf, BuildError> {
    let path = std::env::var_os("PATH");
    for compiler in COMPILERS {
        if let Some(found) = find_tool(compiler, path.as_deref()) {
            return Ok(found);
        }
    }
    Err(BuildError::ToolchainUnavailable(
        "building a C program needs `cc`, `gcc` or `clang` on PATH, and none was found".to_owned(),
    ))
}

fn find_tool(name: &str, path: Option<&OsStr>) -> Option<PathBuf> {
    let path = path?;
    for dir in std::env::split_paths(path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{name}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

fn compile_and_link_units(units: &[CPackageUnitSource]) -> Result<BuiltArtifact, BuildError> {
    let compiler = find_compiler()?;
    let dir = tempfile::tempdir().map_err(|err| BuildError::Io(err.to_string()))?;
    let include_dir = dir.path().join("include");
    let src_dir = dir.path().join("src");
    let obj_dir = dir.path().join("obj");
    fs::create_dir_all(&include_dir).map_err(|err| BuildError::Io(err.to_string()))?;
    fs::create_dir_all(&src_dir).map_err(|err| BuildError::Io(err.to_string()))?;
    fs::create_dir_all(&obj_dir).map_err(|err| BuildError::Io(err.to_string()))?;

    for (name, content) in RUNTIME {
        fs::write(include_dir.join(name), content)
            .map_err(|err| BuildError::Io(err.to_string()))?;
    }

    let executable = dir.path().join("program");
    if units.len() == 1 {
        let source_path = src_dir.join(&units[0].file);
        fs::write(&source_path, &units[0].code).map_err(|err| BuildError::Io(err.to_string()))?;
        let out = Command::new(&compiler)
            .arg("-O0")
            .arg("-pthread")
            .arg("-I")
            .arg(&include_dir)
            .arg(&source_path)
            .arg("-lm")
            .arg("-o")
            .arg(&executable)
            .output()
            .map_err(|err| match err.kind() {
                io::ErrorKind::NotFound => BuildError::ToolchainUnavailable(format!(
                    "compiler `{}` not found",
                    compiler.display()
                )),
                _ => BuildError::CompileFailed(err.to_string()),
            })?;
        if !out.status.success() {
            return Err(BuildError::CompileFailed(
                String::from_utf8_lossy(&out.stderr).trim_end().to_owned(),
            ));
        }
        if !out.stderr.is_empty() {
            eprint!("{}", String::from_utf8_lossy(&out.stderr));
        }
    } else {
        let mut objects = Vec::with_capacity(units.len());
        for (idx, unit) in units.iter().enumerate() {
            let source_path = src_dir.join(&unit.file);
            fs::write(&source_path, &unit.code).map_err(|err| BuildError::Io(err.to_string()))?;
            let stem = Path::new(&unit.file)
                .file_stem()
                .and_then(OsStr::to_str)
                .unwrap_or("unit");
            let object_path = obj_dir.join(format!("{idx}_{stem}.o"));
            let out = Command::new(&compiler)
                .arg("-pthread")
                .arg("-O0")
                .arg("-c")
                .arg(&source_path)
                .arg("-I")
                .arg(&include_dir)
                .arg("-o")
                .arg(&object_path)
                .output()
                .map_err(|err| BuildError::CompileFailed(err.to_string()))?;
            if !out.status.success() {
                return Err(BuildError::CompileFailed(
                    String::from_utf8_lossy(&out.stderr).trim_end().to_owned(),
                ));
            }
            if !out.stderr.is_empty() {
                eprint!("{}", String::from_utf8_lossy(&out.stderr));
            }
            objects.push(object_path);
        }

        let mut link = Command::new(&compiler);
        for object in &objects {
            link.arg(object);
        }
        let out = link
            .arg("-pthread")
            .arg("-lm")
            .arg("-o")
            .arg(&executable)
            .output()
            .map_err(|err| BuildError::LinkFailed(err.to_string()))?;
        if !out.status.success() {
            return Err(BuildError::LinkFailed(
                String::from_utf8_lossy(&out.stderr).trim_end().to_owned(),
            ));
        }
        if !out.stderr.is_empty() {
            eprint!("{}", String::from_utf8_lossy(&out.stderr));
        }
    }

    let bytes = fs::read(&executable).map_err(|err| BuildError::Io(err.to_string()))?;
    Ok(BuiltArtifact { bytes })
}
