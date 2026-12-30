//! Native C compilation and linking for single-file documents and multi-module packages.

use crate::document::{EmitError, emit_c_document};
use crate::package::{CPackageUnitSource, emit_c_package_dir};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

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

#[derive(Debug, Clone)]
struct CachedCRuntime {
    include_dir: PathBuf,
    pch_header: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PchFlavor {
    Clang,
    Gcc,
    None,
}

impl PchFlavor {
    fn extension(self) -> Option<&'static str> {
        match self {
            Self::Clang => Some("pch"),
            Self::Gcc => Some("gch"),
            Self::None => None,
        }
    }
}

fn c_runtime_cache_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("FABER_CACHE_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).join("c-runtime");
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("faber").join("c-runtime");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home)
            .join(".cache")
            .join("faber")
            .join("c-runtime");
    }
    std::env::temp_dir().join("faber-c-runtime")
}

fn fnv1a_pair(chunks: &[&[u8]]) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for chunk in chunks {
        for &b in *chunk {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x0100_0000_01b3);
            h2 = h2.wrapping_mul(0x0100_0000_01b3);
            h2 ^= u64::from(b);
        }
        h1 ^= 0xff;
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
        h2 = h2.wrapping_mul(0x0100_0000_01b3);
        h2 ^= 0xff;
    }
    format!("{h1:016x}{h2:016x}")
}

fn compiler_version_and_flavor(
    compiler: &Path,
    run: &mut dyn FnMut(&mut Command) -> Option<(bool, Vec<u8>, Vec<u8>)>,
) -> (String, PchFlavor) {
    let output = run(Command::new(compiler).arg("--version"));
    let text = output
        .filter(|out| out.0)
        .map(|out| {
            let mut s = String::from_utf8_lossy(&out.1).into_owned();
            if s.trim().is_empty() {
                s = String::from_utf8_lossy(&out.2).into_owned();
            }
            s
        })
        .unwrap_or_default();
    let lower = text.to_ascii_lowercase();
    let flavor = if lower.contains("clang") {
        PchFlavor::Clang
    } else if lower.contains("gcc") || lower.contains("free software foundation") {
        PchFlavor::Gcc
    } else {
        PchFlavor::None
    };
    (text, flavor)
}

fn compiler_identity_digest(compiler: &Path) -> String {
    let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(RUNTIME.len() * 2 + 12);
    chunks.push(b"c-runtime-pch-v2".to_vec());
    chunks.push(b"-O0 -pthread".to_vec());
    chunks.push(compiler.as_os_str().as_encoded_bytes().to_vec());
    if let Ok(resolved) = fs::canonicalize(compiler) {
        chunks.push(resolved.as_os_str().as_encoded_bytes().to_vec());
        if let Ok(meta) = fs::metadata(&resolved) {
            chunks.push(meta.len().to_le_bytes().to_vec());
            if let Ok(modified) = meta.modified()
                && let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH)
            {
                chunks.push(dur.as_nanos().to_le_bytes().to_vec());
            }
        }
    }
    for key in ["DEVELOPER_DIR", "SDKROOT", "CPATH", "C_INCLUDE_PATH"] {
        chunks.push(key.as_bytes().to_vec());
        if let Some(val) = std::env::var_os(key) {
            chunks.push(val.as_encoded_bytes().to_vec());
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(target) = fs::read_link("/var/db/xcode_select_link") {
        chunks.push(target.as_os_str().as_encoded_bytes().to_vec());
    }
    let mut slices: Vec<&[u8]> = Vec::with_capacity(chunks.len() + RUNTIME.len() * 2);
    for chunk in &chunks {
        slices.push(chunk.as_slice());
    }
    for (name, content) in RUNTIME {
        slices.push(name.as_bytes());
        slices.push(content);
    }
    fnv1a_pair(&slices)
}

fn unique_suffix() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{}-{n}", std::process::id())
}

fn existing_pch_header(include_dir: &Path, header_path: &Path) -> Option<PathBuf> {
    if include_dir.join("faber.h.pch").is_file() || include_dir.join("faber.h.gch").is_file() {
        Some(header_path.to_path_buf())
    } else {
        None
    }
}

fn c_runtime_mem_cache() -> &'static Mutex<HashMap<PathBuf, CachedCRuntime>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedCRuntime>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn invalidate_cached_c_pch(compiler: &Path, include_dir: &Path) {
    for ext in ["pch", "gch"] {
        drop(fs::remove_file(include_dir.join(format!("faber.h.{ext}"))));
    }
    if let Some(slot_dir) = include_dir.parent() {
        drop(fs::remove_file(slot_dir.join(".pch-ready")));
    }
    if let Ok(mut guard) = c_runtime_mem_cache().lock() {
        guard.remove(compiler);
    }
}

fn compile_c_with_optional_pch(
    compiler: &Path,
    cached: &CachedCRuntime,
    use_pch: bool,
    build_cmd: impl Fn(Option<&Path>) -> Command,
) -> Result<std::process::Output, BuildError> {
    let pch = use_pch.then_some(cached.pch_header.as_deref()).flatten();
    let out = build_cmd(pch).output().map_err(|err| match err.kind() {
        io::ErrorKind::NotFound => {
            BuildError::ToolchainUnavailable(format!("compiler `{}` not found", compiler.display()))
        }
        _ => BuildError::CompileFailed(err.to_string()),
    })?;
    if out.status.success() || pch.is_none() {
        return Ok(out);
    }
    // Retry once without `-include <pch_header>`. Only invalidate the cache
    // slot when the retry succeeds so ordinary C syntax errors still fail
    // closed without discarding a valid precompiled header.
    let retry = build_cmd(None).output().map_err(|err| match err.kind() {
        io::ErrorKind::NotFound => {
            BuildError::ToolchainUnavailable(format!("compiler `{}` not found", compiler.display()))
        }
        _ => BuildError::CompileFailed(err.to_string()),
    })?;
    if retry.status.success() {
        invalidate_cached_c_pch(compiler, &cached.include_dir);
    }
    Ok(retry)
}

/// Open a directory handle with the minimal access needed for `File::set_times`.
/// On Windows, `CreateFileW` needs `FILE_FLAG_BACKUP_SEMANTICS` for directories
/// and `SetFileInformationByHandle` needs `FILE_WRITE_ATTRIBUTES`.
fn open_dir_for_touch(path: &Path) -> io::Result<fs::File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        fs::OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
    }
    #[cfg(not(windows))]
    {
        fs::File::open(path)
    }
}

// Best-effort retention: refresh the active slot before considering old siblings.
fn prune_runtime_cache(root: &std::path::Path, active: &std::path::Path) {
    use std::time::{Duration, SystemTime};
    const MAX_AGE: Duration = Duration::from_secs(30 * 24 * 60 * 60);
    if let Ok(dir) = open_dir_for_touch(active) {
        let _ = dir.set_times(fs::FileTimes::new().set_modified(SystemTime::now()));
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.len() != 32
            || !name
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || entry.path() == active
        {
            continue;
        }
        if entry.file_type().is_ok_and(|t| t.is_dir())
            && entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > MAX_AGE)
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn ensure_cached_c_runtime(compiler: &Path) -> Result<CachedCRuntime, BuildError> {
    ensure_cached_c_runtime_with(compiler, &mut |cmd| {
        cmd.output()
            .ok()
            .map(|out| (out.status.success(), out.stdout, out.stderr))
    })
}

fn ensure_cached_c_runtime_with(
    compiler: &Path,
    run: &mut dyn FnMut(&mut Command) -> Option<(bool, Vec<u8>, Vec<u8>)>,
) -> Result<CachedCRuntime, BuildError> {
    let map = c_runtime_mem_cache();
    if let Ok(guard) = map.lock()
        && let Some(hit) = guard.get(compiler)
        && hit.include_dir.join("faber.h").is_file()
        && hit
            .pch_header
            .as_ref()
            .is_none_or(|hdr| existing_pch_header(&hit.include_dir, hdr).is_some())
    {
        if let Some(active) = hit.include_dir.parent() {
            prune_runtime_cache(&c_runtime_cache_root(), active);
        }
        return Ok(hit.clone());
    }

    let digest = compiler_identity_digest(compiler);
    let cache_root = c_runtime_cache_root();
    fs::create_dir_all(&cache_root).map_err(|err| BuildError::Io(err.to_string()))?;
    let slot_dir = cache_root.join(&digest);
    let include_dir = slot_dir.join("include");
    let header_path = include_dir.join("faber.h");
    let ready_marker = slot_dir.join(".pch-ready");

    // Fast warm path across processes: zero `cc --version` spawn when the slot
    // is already published on disk.
    if header_path.is_file() && ready_marker.is_file() {
        let cached = CachedCRuntime {
            pch_header: existing_pch_header(&include_dir, &header_path),
            include_dir,
        };
        if let Ok(mut guard) = map.lock() {
            guard.insert(compiler.to_path_buf(), cached.clone());
        }
        prune_runtime_cache(&cache_root, &slot_dir);
        return Ok(cached);
    }

    // 1. Atomically publish the 17 runtime headers into `<slot>/include/`.
    if !header_path.is_file() {
        let stage_dir = cache_root.join(format!(".stage-{digest}-{}", unique_suffix()));
        let stage_include = stage_dir.join("include");
        fs::create_dir_all(&stage_include).map_err(|err| BuildError::Io(err.to_string()))?;
        for (name, content) in RUNTIME {
            fs::write(stage_include.join(name), content)
                .map_err(|err| BuildError::Io(err.to_string()))?;
        }
        if fs::rename(&stage_dir, &slot_dir).is_err() {
            drop(fs::remove_dir_all(&stage_dir));
            if !header_path.is_file() {
                return Err(BuildError::Io(
                    "could not publish complete C runtime cache".to_owned(),
                ));
            }
        }
    }

    // 2. Cold path only: probe compiler flavor once and build a precompiled header
    // directly against the final `faber.h` path so Clang/GCC record the canonical
    // header path, then rename atomically into place.
    let (_version, flavor) = compiler_version_and_flavor(compiler, run);
    let pch_header = if let Some(ext) = flavor.extension() {
        let pch_path = include_dir.join(format!("faber.h.{ext}"));
        if pch_path.is_file() {
            Some(header_path)
        } else {
            let tmp_pch = include_dir.join(format!(".faber.h.{ext}.tmp.{}", unique_suffix()));
            let ok = run(Command::new(compiler)
                .arg("-x")
                .arg("c-header")
                .arg("-O0")
                .arg("-pthread")
                .arg("-I")
                .arg(&include_dir)
                .arg(&header_path)
                .arg("-o")
                .arg(&tmp_pch))
            .is_some_and(|out| out.0 && tmp_pch.is_file());
            if ok {
                if fs::rename(&tmp_pch, &pch_path).is_err() {
                    drop(fs::remove_file(&tmp_pch));
                }
                pch_path.is_file().then_some(header_path)
            } else {
                drop(fs::remove_file(&tmp_pch));
                None
            }
        }
    } else {
        None
    };
    drop(fs::write(&ready_marker, b"v2\n"));

    let cached = CachedCRuntime {
        include_dir,
        pch_header,
    };
    if let Ok(mut guard) = map.lock() {
        guard.insert(compiler.to_path_buf(), cached.clone());
    }
    prune_runtime_cache(&cache_root, &slot_dir);
    Ok(cached)
}

fn compile_and_link_units(units: &[CPackageUnitSource]) -> Result<BuiltArtifact, BuildError> {
    let compiler = find_compiler()?;
    let cached = ensure_cached_c_runtime(&compiler)?;
    let dir = tempfile::tempdir().map_err(|err| BuildError::Io(err.to_string()))?;
    let src_dir = dir.path().join("src");
    let obj_dir = dir.path().join("obj");
    fs::create_dir_all(&src_dir).map_err(|err| BuildError::Io(err.to_string()))?;
    fs::create_dir_all(&obj_dir).map_err(|err| BuildError::Io(err.to_string()))?;

    let executable = dir.path().join(executable_filename());
    if units.len() == 1 {
        let source_path = src_dir.join(&units[0].file);
        fs::write(&source_path, &units[0].code).map_err(|err| BuildError::Io(err.to_string()))?;
        let use_pch = cached.pch_header.is_some() && units[0].code.contains("#include \"faber.h\"");
        let out = compile_c_with_optional_pch(&compiler, &cached, use_pch, |pch_header| {
            let mut cmd = Command::new(&compiler);
            cmd.arg("-O0")
                .arg("-pthread")
                .arg("-I")
                .arg(&cached.include_dir);
            if let Some(pch_header) = pch_header {
                cmd.arg("-include").arg(pch_header);
            }
            cmd.arg(&source_path).arg("-lm").arg("-o").arg(&executable);
            cmd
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
        let mut unit_jobs = Vec::with_capacity(units.len());
        for (idx, unit) in units.iter().enumerate() {
            let source_path = src_dir.join(&unit.file);
            fs::write(&source_path, &unit.code).map_err(|err| BuildError::Io(err.to_string()))?;
            let stem = Path::new(&unit.file)
                .file_stem()
                .and_then(OsStr::to_str)
                .unwrap_or("unit");
            let object_path = obj_dir.join(format!("{idx}_{stem}.o"));
            let use_pch = cached.pch_header.is_some() && unit.code.contains("#include \"faber.h\"");
            unit_jobs.push((source_path, object_path, use_pch));
        }

        let results: Vec<Result<Vec<u8>, BuildError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(unit_jobs.len());
            for (source_path, object_path, use_pch) in &unit_jobs {
                let compiler = &compiler;
                let cached = &cached;
                handles.push(scope.spawn(move || {
                    let out =
                        compile_c_with_optional_pch(compiler, cached, *use_pch, |pch_header| {
                            let mut cmd = Command::new(compiler);
                            cmd.arg("-pthread")
                                .arg("-O0")
                                .arg("-c")
                                .arg("-I")
                                .arg(&cached.include_dir);
                            if let Some(pch_header) = pch_header {
                                cmd.arg("-include").arg(pch_header);
                            }
                            cmd.arg(source_path).arg("-o").arg(object_path);
                            cmd
                        })?;
                    if !out.status.success() {
                        return Err(BuildError::CompileFailed(
                            String::from_utf8_lossy(&out.stderr).trim_end().to_owned(),
                        ));
                    }
                    Ok(out.stderr)
                }));
            }
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        Err(BuildError::CompileFailed(
                            "C compile worker panicked".to_owned(),
                        ))
                    })
                })
                .collect()
        });

        for res in results {
            let stderr = res?;
            if !stderr.is_empty() {
                eprint!("{}", String::from_utf8_lossy(&stderr));
            }
        }

        let mut link = Command::new(&compiler);
        for (_, object_path, _) in &unit_jobs {
            link.arg(object_path);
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

#[cfg(test)]
#[path = "build_test.rs"]
mod tests;

fn executable_filename() -> &'static str {
    if cfg!(windows) {
        "program.exe"
    } else {
        "program"
    }
}

/// Expose the same cached headers used by the emitter builder to bundled corpus builds.
pub fn corpus_cached_runtime(
    compiler: &Path,
    run: &mut dyn FnMut(&mut Command) -> Option<(bool, Vec<u8>, Vec<u8>)>,
) -> Option<(PathBuf, Option<PathBuf>)> {
    ensure_cached_c_runtime_with(compiler, run)
        .ok()
        .map(|cached| (cached.include_dir, cached.pch_header))
}

/// Invalidate a cached PCH after a successful compilation without it.
pub fn corpus_invalidate_pch(compiler: &Path, include_dir: &Path) {
    invalidate_cached_c_pch(compiler, include_dir);
}
