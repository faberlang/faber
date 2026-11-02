//! Native executable linking for the Cranelift object-output route.
//!
//! The compiler lowers analyzed HIR through validated MIR and emits a relocatable
//! host object. This module accepts those bytes, writes an object file, selects a
//! matching runtime archive, and invokes the system C linker driver. It does not
//! lower MIR or validate object contents. `cmd` chooses paths, reports returned
//! diagnostics, and decides whether to run the resulting executable.
//!
//! A matching embedded archive is staged without Cargo. Otherwise the runtime
//! is built from the checkout recorded at compiler build time; debug/release
//! selects that Cargo profile, not a different embedded archive. Archives are
//! copied into a triple-and-content-addressed cache before linking, avoiding
//! races with Cargo replacing its live static library. Dead stripping keeps
//! unused runtime dependencies out of small executables.
//!
//! Host triples are limited by `host_target_triple`; no cross-compilation route
//! is provided. Filesystem, runtime build, and linker failures return named
//! diagnostics without fallback or process exit. Object files, executables, Cargo
//! artifacts, and cached archives are not removed here, including on link failure.
//! `clif_jit` is the separate in-process route: it uses the runtime linked into
//! Faber rather than these archive files or a child linker.

use radix::module::diagnostics::Diagnostic;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// System C driver used only for linking the object and Rust runtime archive.
/// Resolved by process `PATH` at launch; there is no compiler fallback or probe.
const LINKER: &str = "cc";

/// File name of the runtime archive on this host.
const ARCHIVE_NAME: &str = "libfaber_rt_clif.a";

// The embedded prebuilt archive: `Some((triple, bytes))` only in a build
// with the `prebuilt-clif-runtime` feature, else `None`. Profile alone does
// not select it; `ensure_runtime_archive` also checks the host triple.
include!(concat!(env!("OUT_DIR"), "/clif_runtime_prebuilt.rs"));

/// Construct a product diagnostic with a stable runtime/linker issue fact.
fn issue(message: impl Into<String>, issue: &str) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg("issue", issue)
}

/// Locate the build-time checkout, not the caller's current working directory.
/// If canonicalization fails, retain the compile-time manifest-relative spelling;
/// `ensure_runtime_archive` reports a missing runtime manifest before launching Cargo.
fn checkout_root() -> PathBuf {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::canonicalize(&own).unwrap_or(own)
}

/// Platform arguments after the object and archive: dead-strip plus the
/// system libraries used by this native route. macOS uses its dead-strip flag;
/// the other branch uses GNU-style section collection plus math, dl, and pthread.
/// These flags do not establish support beyond the host-triple allowlist.
fn platform_link_args() -> &'static [&'static str] {
    if cfg!(target_os = "macos") {
        &["-Wl,-dead_strip"]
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

/// Build (or reuse) the `runtime/clif` archive and return its path.
///
/// A matching embedded archive needs neither a Rust toolchain nor a checkout.
/// Without one, build the archive with Cargo from the build-time checkout's
/// `runtime/clif`, using `--locked`. `release` affects only this Cargo build.
/// Both paths stage archive bytes in the shared cache before returning a path.
/// Cargo output is captured; failure includes stderr in the returned diagnostic.
/// Successful build output is not forwarded. There is no subprocess timeout.
/// Host validation on the fallback path occurs after building/reading the archive,
/// so an unsupported host can still leave Cargo artifacts before being refused.
/// Missing/unsupported host runtime, build, read, and cache-write failures all
/// use `clif_runtime_archive_unavailable`.
fn ensure_runtime_archive(release: bool) -> Result<PathBuf, Diagnostic> {
    if let Some((triple, bytes)) = PREBUILT_CLIF_RUNTIME
        && host_clif_target_triple().is_ok_and(|host| host == triple)
    {
        return stage_runtime_archive(&super::embedded_runtime::cache_dir(), triple, bytes);
    }
    let root = checkout_root();
    let manifest = root.join("runtime").join("clif").join("Cargo.toml");
    if !manifest.is_file() {
        return Err(issue(
            format!(
                "the clif runtime crate is not available at {} (an installed faber embeds it at release)",
                manifest.display()
            ),
            "clif_runtime_archive_unavailable",
        ));
    }
    // Cargo holds an exclusive build-directory lock for the whole command.
    // A dedicated runtime target directory keeps native links from waiting behind
    // unrelated workspace builds; sibling runtime builds still serialize in Cargo.
    let target_dir = root.join("target").join("clif-runtime");
    let mut build = Command::new("cargo");
    build
        .args(["build", "--locked", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir);
    if release {
        build.arg("--release");
    }
    let mut run_cargo = || {
        build
            .output()
            .map_err(|error| {
                issue(
                    format!("cannot run cargo to build the clif runtime: {error}"),
                    "clif_runtime_archive_unavailable",
                )
            })
            .and_then(|output| {
                output.status.success().then_some(()).ok_or_else(|| {
                    issue(
                        format!(
                            "building the clif runtime failed: {}",
                            String::from_utf8_lossy(&output.stderr)
                        ),
                        "clif_runtime_archive_unavailable",
                    )
                })
            })
    };
    run_cargo()?;
    let archive = target_dir
        .join(if release { "release" } else { "debug" })
        .join(ARCHIVE_NAME);
    // Link a content-addressed copy, never the live cargo output: concurrent
    // `faber build -t clif` processes each run cargo over the same target
    // directory, and a rebuild replaces `target/<profile>/libfaber_rt_clif.a`
    // (unlink, then rename) — a sibling's linker that opens the live path in
    // that window dies with `ld: library ... not found`. The staged copy is
    // independent of Cargo's live output, as with an embedded archive.
    let read_archive = |missing_ok: bool| -> Result<Option<Vec<u8>>, Diagnostic> {
        match fs::read(&archive) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if missing_ok && error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(issue(
                format!("failed to read '{}': {error}", archive.display()),
                "clif_runtime_archive_unavailable",
            )),
        }
    };
    let bytes = match read_archive(true)? {
        Some(bytes) => bytes,
        None => {
            // The read met a sibling rebuild's replace window; re-running
            // cargo waits out the sibling holding the target lock and
            // restores the archive before the second read.
            run_cargo()?;
            read_archive(false)?.ok_or_else(|| {
                issue(
                    format!(
                        "the clif runtime archive is missing at {}",
                        archive.display()
                    ),
                    "clif_runtime_archive_unavailable",
                )
            })?
        }
    };
    let triple = host_clif_target_triple()?;
    stage_runtime_archive(&super::embedded_runtime::cache_dir(), &triple, &bytes)
}

/// Write a host object under `out_dir` and link an executable named `stem`.
///
/// `object` must be compiler-produced relocatable bytes for this host and its
/// runtime ABI; these bytes are not inspected before linking. The caller must
/// supply a nonempty file stem without path separators and coordinate concurrent
/// use of the same output names. The directory is created as needed, and existing
/// `{stem}.o` and executable outputs may be overwritten. Success returns the path
/// chosen for the executable; it does not execute it or test its behavior.
///
/// `release` selects the runtime Cargo profile only when an embedded archive is
/// not usable. It does not optimize the supplied object bytes. The linker runs
/// with captured output and no timeout; successful linker output is discarded.
/// Neither the object nor failed-link output is cleaned up by this function.
///
/// # Errors
///
/// Returns `clif_runtime_archive_unavailable` for unsupported hosts or failure to
/// locate/build/read/stage the runtime; `clif_link_failed` for output creation,
/// linker spawn, or unsuccessful linking. Output-creation errors additionally
/// carry the shared cannot-create exit classification.
pub fn link_executable(
    object: &[u8],
    out_dir: &Path,
    stem: &str,
    release: bool,
) -> Result<PathBuf, Diagnostic> {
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
    let archive = ensure_runtime_archive(release)?;
    let executable = out_dir.join(stem);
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
/// comparison; a damaged entry is replaced. Both embedded and Cargo-built bytes
/// use this path, insulating linkers from replacement of the live Cargo archive.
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
