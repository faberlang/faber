//! Native executable linking for the Cranelift object-output route.
//!
//! The compiler lowers analyzed HIR through validated MIR and emits a relocatable
//! host object. This module accepts those bytes, writes an object file, selects a
//! matching runtime archive, and invokes the system C linker driver. It does not
//! lower MIR or validate object contents. `cmd` chooses paths, reports returned
//! diagnostics, and decides whether to run the resulting executable.
//!
//! Only a matching embedded archive is staged before linking; this route never
//! consults a checkout or launches Cargo. Archives are copied into a triple-and-
//! content-addressed cache before linking, avoiding races with concurrent staging.
//! Dead stripping keeps unused runtime dependencies out of small executables.
//!
//! Host triples are limited by `host_target_triple`; no cross-compilation route
//! is provided. Filesystem and linker failures return named diagnostics without
//! fallback or process exit. Object files, executables, and cached archives are
//! not removed here, including on link failure. `clif_jit` is the separate
//! in-process route: it uses the runtime linked into Faber rather than these
//! archive files or a child linker.

use radix::module::diagnostics::Diagnostic;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// System C driver used only for linking the object and Rust runtime archive.
/// Resolved by process `PATH` at launch; there is no compiler fallback or probe.
const LINKER: &str = "cc";

// The embedded prebuilt archive: `Some((triple, bytes))` only in a build
// with the `prebuilt-clif-runtime` feature, else `None`. Profile alone does
// not select it; `ensure_runtime_archive` also checks the host triple.
include!(concat!(env!("OUT_DIR"), "/clif_runtime_prebuilt.rs"));

/// Construct a product diagnostic with a stable runtime/linker issue fact.
fn issue(message: impl Into<String>, issue: &str) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg("issue", issue)
}

/// Platform arguments after the object and archive: dead-strip plus the
/// system libraries used by this native route. macOS links the frameworks
/// needed by native certificate loading; other hosts use GNU-style section
/// collection plus math, dl, and pthread.
/// These flags do not establish support beyond the host-triple allowlist.
fn platform_link_args() -> &'static [&'static str] {
    if cfg!(target_os = "macos") {
        &[
            "-Wl,-dead_strip",
            "-framework",
            "Security",
            "-framework",
            "CoreFoundation",
        ]
    } else {
        &["-Wl,--gc-sections", "-lm", "-ldl", "-lpthread"]
    }
}

/// The canonical host triple for the native `clif` route, or a structured
/// diagnostic. Native host builds only: the object is emitted for the host
/// triple and there is no cross-compilation support table.
fn host_clif_target_triple() -> Result<String, Diagnostic> {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    super::host_target_triple(arch, os).ok_or_else(|| {
        issue(
            format!(
                "clif does not support host {arch}-{os}; supported: aarch64/x86_64 macOS + aarch64/x86_64 Linux (native host builds only, no cross compile)"
            ),
            "clif_runtime_archive_unavailable",
        )
    })
}

/// Select the embedded runtime archive for `host`, or report that this faber
/// does not carry one for that host.
fn embedded_runtime_for_host<'a>(
    embedded: Option<(&'a str, &'a [u8])>,
    host: &str,
) -> Result<(&'a str, &'a [u8]), Diagnostic> {
    match embedded {
        Some((triple, bytes)) if triple == host => Ok((triple, bytes)),
        _ => Err(issue(
            format!("this faber carries no clif runtime for host {host}"),
            "clif_runtime_archive_unavailable",
        )),
    }
}

/// Whether this binary carries an embedded `runtime/clif` archive matching the
/// current host triple.
pub fn has_embedded_runtime() -> bool {
    host_clif_target_triple()
        .and_then(|host| embedded_runtime_for_host(PREBUILT_CLIF_RUNTIME, &host))
        .is_ok()
}

/// Return the matching embedded `runtime/clif` archive staged in the shared cache.
///
/// There is no checkout or Cargo fallback. `clif_runtime_archive_unavailable`
/// identifies unsupported hosts and faber binaries without a matching archive.
fn ensure_runtime_archive() -> Result<PathBuf, Diagnostic> {
    let host = host_clif_target_triple()?;
    let (triple, bytes) = embedded_runtime_for_host(PREBUILT_CLIF_RUNTIME, &host)?;
    stage_runtime_archive(&super::embedded_runtime::cache_dir(), triple, bytes)
}

/// Write a host object under `out_dir` and link an executable named `stem`.
///
/// `object` must be compiler-produced relocatable bytes for this host and its
/// runtime ABI; these bytes are not inspected before linking. The caller must
/// supply a nonempty file stem without path separators and coordinate concurrent
/// use of the same output names. The directory is created as needed, existing
/// `{stem}.o` and executable outputs may be overwritten, and an existing
/// directory at the executable path is refused before the object is written.
/// Success returns the path
/// chosen for the executable; it does not execute it or test its behavior.
///
/// The runtime archive must be embedded in this faber for the current host.
/// Neither the object nor failed-link output is cleaned up by this function.
///
/// # Errors
///
/// Returns `clif_runtime_archive_unavailable` when the current host archive is
/// not embedded; `clif_link_failed` for output creation, linker spawn, or
/// unsuccessful linking. Output-creation errors additionally carry the shared
/// cannot-create exit classification.
pub fn link_executable(object: &[u8], out_dir: &Path, stem: &str) -> Result<PathBuf, Diagnostic> {
    fs::create_dir_all(out_dir).map_err(|error| {
        issue(
            format!("failed to create '{}': {error}", out_dir.display()),
            "clif_link_failed",
        )
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    let executable = out_dir.join(stem);
    if executable.is_dir() {
        return Err(issue(
            format!(
                "cannot write the linked executable '{}': that path is a directory; choose another destination with `--out-dir`",
                executable.display()
            ),
            "clif_link_failed",
        )
        .with_arg("reason", "output_path_is_directory")
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        ));
    }
    let object_path = out_dir.join(format!("{stem}.o"));
    fs::write(&object_path, object).map_err(|error| {
        issue(
            format!("failed to write '{}': {error}", object_path.display()),
            "clif_link_failed",
        )
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    let archive = ensure_runtime_archive()?;
    let output = Command::new(LINKER)
        .arg(&object_path)
        .arg(&archive)
        .args(platform_link_args())
        .arg("-o")
        .arg(&executable)
        .output()
        .map_err(|error| {
            issue(
                format!("cannot run the linker '{LINKER}': {error}"),
                "clif_link_failed",
            )
        })?;
    if !output.status.success() {
        return Err(issue(
            format!(
                "linking with '{LINKER}' failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ),
            "clif_link_failed",
        ));
    }
    Ok(executable)
}

/// Materialize a runtime archive under `cache`, content addressed by its
/// digest, and return its path. An existing entry is reused only after a byte
/// comparison; a damaged entry is replaced. The embedded payload is copied into
/// the cache before linking, so linkers use an immutable content-addressed path.
/// `triple` is a trusted, path-safe host tag, not inferred from the bytes. The
/// digest distinguishes payloads but does not validate object format or runtime ABI.
///
/// Staging writes use a process/sequence-specific sibling and rename whole content
/// into place. No fsync is performed, and a failed rename can leave the staging
/// file behind. Cache I/O failures use `clif_runtime_archive_unavailable`.
fn stage_runtime_archive(cache: &Path, triple: &str, bytes: &[u8]) -> Result<PathBuf, Diagnostic> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
    let digest = handroll::sha256_hex(bytes);
    let dir = cache.join("clif");
    let archive = dir.join(format!("libfaber_rt_clif-{triple}-{digest}.a"));
    if archive.is_file() && fs::read(&archive).is_ok_and(|stored| stored == bytes) {
        return Ok(archive);
    }
    fs::create_dir_all(&dir).map_err(|error| {
        issue(
            format!("failed to create '{}': {error}", dir.display()),
            "clif_runtime_archive_unavailable",
        )
    })?;
    // Unique per call: concurrent callers write disjoint staging files and
    // the rename lands whole content, so no reader ever sees a torn archive.
    let staging = dir.join(format!(
        ".libfaber_rt_clif.{}.{}.tmp",
        std::process::id(),
        STAGING_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&staging, bytes).map_err(|error| {
        issue(
            format!("failed to write '{}': {error}", staging.display()),
            "clif_runtime_archive_unavailable",
        )
    })?;
    fs::rename(&staging, &archive).map_err(|error| {
        issue(
            format!("failed to place '{}': {error}", archive.display()),
            "clif_runtime_archive_unavailable",
        )
    })?;
    Ok(archive)
}

#[cfg(test)]
#[path = "clif_build_test.rs"]
mod tests;
