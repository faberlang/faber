use crate::document::{EmitError, emit_swift_document};
use crate::package::emit_swift_package_dir;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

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
fn faber_cache_dir() -> PathBuf {
    let nonempty = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(dir) = nonempty("FABER_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    if let Some(dir) = nonempty("XDG_CACHE_HOME") {
        return PathBuf::from(dir).join("faber");
    }
    if let Some(home) = nonempty("HOME") {
        return PathBuf::from(home).join(".cache").join("faber");
    }
    std::env::temp_dir().join("faber")
}

fn swiftc_version_signature() -> Result<&'static str, BuildError> {
    static VERSION: OnceLock<String> = OnceLock::new();
    if let Some(v) = VERSION.get() {
        return Ok(v.as_str());
    }
    let out = Command::new("swiftc")
        .arg("--version")
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                BuildError::ToolchainUnavailable(e.to_string())
            } else {
                BuildError::Io(e.to_string())
            }
        })?;
    if !out.status.success() {
        return Err(BuildError::ToolchainUnavailable(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    drop(VERSION.set(text));
    Ok(VERSION.get().map_or("", String::as_str))
}

fn swift_target_label() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "arm64-apple-macos15.0"
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "x86_64-apple-macos15.0"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "host"
    }
}

fn runtime_cache_ready(dir: &Path) -> bool {
    dir.join(".ready").is_file()
        && dir.join("libFaberRuntime.a").is_file()
        && dir.join("FaberRuntime.swiftmodule").is_file()
}

// A shared lease covers the entire compiler invocation. Pruning is best effort and
// only runs with an exclusive lease, so another process never loses active files.
fn cache_lease(root: &Path, live: &Path) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(root)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(".retention.lock"))?;
    if lock.try_lock().is_ok() {
        prune_cache(root, live);
        lock.unlock()?;
    }
    lock.lock_shared()?;
    Ok(lock)
}

fn prune_cache(root: &Path, live: &Path) {
    const TTL: std::time::Duration = std::time::Duration::from_secs(30 * 24 * 60 * 60);
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let key = name.as_ref();
        if key.len() != 24 || !key.bytes().all(|b| b.is_ascii_hexdigit()) || path == live {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        if meta
            .modified()
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > TTL)
        {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

fn ensure_cached_swift_runtime() -> Result<(PathBuf, std::fs::File), BuildError> {
    let mut hasher = handroll::sha256::Sha256::new();
    hasher.update(b"faber-swift-runtime-v1\0");
    hasher.update(swiftc_version_signature()?.as_bytes());
    hasher.update(b"\0");
    hasher.update(swift_target_label().as_bytes());
    hasher.update(b"\0");
    for (name, contents) in RUNTIME {
        hasher.update(name.as_bytes());
        hasher.update(b"\0");
        hasher.update(contents.as_bytes());
        hasher.update(b"\0");
    }
    let digest = hasher.finalize_hex();
    let key = &digest[..24];

    let cache_root = faber_cache_dir().join("swift-runtime");
    let runtime_dir = cache_root.join(key);
    let lease =
        cache_lease(&cache_root, &runtime_dir).map_err(|e| BuildError::Io(e.to_string()))?;
    if runtime_cache_ready(&runtime_dir) {
        return Ok((runtime_dir, lease));
    }

    std::fs::create_dir_all(&cache_root).map_err(|e| BuildError::Io(e.to_string()))?;
    let lock_path = cache_root.join(format!("{key}.lock"));
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|e| BuildError::Io(e.to_string()))?;
    lock_file
        .lock()
        .map_err(|e| BuildError::Io(e.to_string()))?;

    if runtime_cache_ready(&runtime_dir) {
        return Ok((runtime_dir, lease));
    }

    let staging = tempfile::tempdir_in(&cache_root).map_err(|e| BuildError::Io(e.to_string()))?;
    let stage = staging.path();
    let mut files = Vec::with_capacity(RUNTIME.len());
    for (name, contents) in RUNTIME {
        let path = stage.join(name);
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
    .arg(stage.join("FaberRuntime.swiftmodule"))
    .args(["-static", "-emit-library", "-o"])
    .arg(stage.join("libFaberRuntime.a"))
    .args(&files);
    run(&mut cmd)?;

    std::fs::create_dir_all(&runtime_dir).map_err(|e| BuildError::Io(e.to_string()))?;
    for artifact in ["FaberRuntime.swiftmodule", "libFaberRuntime.a"] {
        std::fs::rename(stage.join(artifact), runtime_dir.join(artifact))
            .map_err(|e| BuildError::Io(e.to_string()))?;
    }
    let tmp_ready = runtime_dir.join(format!(".ready.tmp.{}", std::process::id()));
    std::fs::write(&tmp_ready, key).map_err(|e| BuildError::Io(e.to_string()))?;
    std::fs::rename(&tmp_ready, runtime_dir.join(".ready"))
        .map_err(|e| BuildError::Io(e.to_string()))?;
    drop(lock_file);

    Ok((runtime_dir, lease))
}

pub(crate) fn build(code: String) -> Result<Artifact, BuildError> {
    let (runtime_dir, _lease) = ensure_cached_swift_runtime()?;
    let dir = tempfile::tempdir().map_err(|e| BuildError::Io(e.to_string()))?;
    let root = dir.path();
    let source = root.join("program.swift");
    std::fs::write(&source, code).map_err(|e| BuildError::Io(e.to_string()))?;
    let artifact = root.join(executable_filename());
    let mut cmd = Command::new("swiftc");
    target(&mut cmd);
    cmd.arg(source)
        .arg("-o")
        .arg(&artifact)
        .arg("-I")
        .arg(&runtime_dir)
        .arg("-L")
        .arg(&runtime_dir)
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

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn stale_cache_slots_are_pruned_without_removing_live_or_active_slots() {
        let root = tempfile::tempdir().unwrap();
        let old = root.path().join("aaaaaaaaaaaaaaaaaaaaaaaa");
        let live = root.path().join("bbbbbbbbbbbbbbbbbbbbbbbb");
        for dir in [&old] {
            std::fs::create_dir(&dir).unwrap();
            std::fs::write(dir.join(".ready"), "ready").unwrap();
            let file = std::fs::File::open(dir).unwrap();
            file.set_times(std::fs::FileTimes::new().set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(31 * 24 * 60 * 60),
            ))
            .unwrap();
        }
        // A shared lease prevents pruning while a different slot is in use.
        let active = cache_lease(root.path(), &old).unwrap();
        std::fs::create_dir(&live).unwrap();
        std::fs::write(live.join(".ready"), "ready").unwrap();
        std::fs::File::open(&live)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(31 * 24 * 60 * 60),
            ))
            .unwrap();
        let concurrent = cache_lease(root.path(), &live).unwrap();
        assert!(old.is_dir());
        drop(concurrent);
        drop(active);
        let _lease = cache_lease(root.path(), &live).unwrap();
        assert!(!old.exists());
        assert!(live.join(".ready").is_file());
    }
}

#[cfg(test)]
mod readiness_tests {
    use super::*;
    use std::fs;

    #[test]
    fn runtime_cache_requires_all_artifacts() {
        let root = tempfile::tempdir().unwrap();
        let names = [".ready", "libFaberRuntime.a", "FaberRuntime.swiftmodule"];
        assert!(!runtime_cache_ready(root.path()));
        for name in names {
            fs::write(root.path().join(name), "").unwrap();
        }
        assert!(runtime_cache_ready(root.path()));
        for name in names {
            fs::remove_file(root.path().join(name)).unwrap();
            assert!(!runtime_cache_ready(root.path()));
            fs::write(root.path().join(name), "").unwrap();
        }
    }
}

fn executable_filename() -> &'static str {
    if cfg!(windows) {
        "program.exe"
    } else {
        "program"
    }
}

#[cfg(test)]
mod filename_tests {
    use super::executable_filename;

    #[test]
    fn executable_filename_matches_platform() {
        #[cfg(windows)]
        assert_eq!(executable_filename(), "program.exe");
        #[cfg(not(windows))]
        assert_eq!(executable_filename(), "program");
    }
}
