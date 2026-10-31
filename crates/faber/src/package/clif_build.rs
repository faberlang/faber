//! Native `clif` product build (goal `radix-mir-clif`, unit C4b).
//!
//! The compiler emits one relocatable object for the host triple
//! ([`radix::module::Output::ClifObject`]); this module writes it and links
//! it, through the system C linker, against the `runtime/clif` archive. The
//! link line carries the platform dead-strip flag: without it the same
//! inputs measured 13 MB and pulled the TLS stack into every program.
//!
//! The archive comes from the checkout's `runtime/clif` crate, built once
//! with cargo. A release binary (the `prebuilt-clif-runtime` feature) instead
//! embeds the prebuilt archive for its target triple, materializes it under
//! the cache directory on first use and never needs a checkout or cargo. A
//! missing checkout, cargo or linker fails closed with a named issue; there
//! is no fallback route.

use radix::module::diagnostics::Diagnostic;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// The linker driver. Faber's native route needs only a C linker.
const LINKER: &str = "cc";

/// File name of the runtime archive on this host.
const ARCHIVE_NAME: &str = "libfaber_rt_clif.a";

// The embedded prebuilt archive: `Some((triple, bytes))` only in a build
// with the `prebuilt-clif-runtime` feature (the release build), else `None`.
include!(concat!(env!("OUT_DIR"), "/clif_runtime_prebuilt.rs"));

fn issue(message: impl Into<String>, issue: &str) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg("issue", issue)
}

/// The own checkout's root, two levels above this crate's manifest directory.
fn checkout_root() -> PathBuf {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::canonicalize(&own).unwrap_or(own)
}

/// Platform arguments after the object and archive: dead-strip plus the
/// system libraries a Rust staticlib needs.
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
/// A release binary carries the archive prebuilt for its triple: no Rust
/// toolchain and no checkout are involved. A dev checkout (no prebuilt
/// archive, or an archive embedded for a different triple) builds it with
/// cargo from `runtime/clif`.
fn ensure_runtime_archive(release: bool) -> Result<PathBuf, Diagnostic> {
    if let Some((triple, bytes)) = PREBUILT_CLIF_RUNTIME
        && host_clif_target_triple().is_ok_and(|host| host == triple)
    {
        return materialize_prebuilt_archive(&super::embedded_runtime::cache_dir(), triple, bytes);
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
    let target_dir = root.join("target");
    let mut build = Command::new("cargo");
    build
        .args(["build", "--locked", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir);
    if release {
        build.arg("--release");
    }
    let output = build.output().map_err(|error| {
        issue(
            format!("cannot run cargo to build the clif runtime: {error}"),
            "clif_runtime_archive_unavailable",
        )
    })?;
    if !output.status.success() {
        return Err(issue(
            format!(
                "building the clif runtime failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ),
            "clif_runtime_archive_unavailable",
        ));
    }
    let archive = target_dir
        .join(if release { "release" } else { "debug" })
        .join(ARCHIVE_NAME);
    if archive.is_file() {
        Ok(archive)
    } else {
        Err(issue(
            format!(
                "the clif runtime archive is missing at {}",
                archive.display()
            ),
            "clif_runtime_archive_unavailable",
        ))
    }
}

/// Write `object` under `out_dir` and link it into an executable named after
/// `stem`. Returns the executable path.
///
/// # Errors
///
/// `clif_runtime_archive_unavailable` when the runtime archive cannot be
/// built; `clif_link_failed` when the linker is missing or rejects the link.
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

/// Materialize the embedded archive for `triple` under `cache`, content
/// addressed by its digest, and return its path. A cache entry whose bytes no
/// longer match the embedded ones is rewritten, so a damaged or stale entry
/// never links.
fn materialize_prebuilt_archive(
    cache: &Path,
    triple: &str,
    bytes: &[u8],
) -> Result<PathBuf, Diagnostic> {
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
mod tests {
    use super::*;

    #[test]
    fn prebuilt_archive_rides_only_with_the_feature() {
        // Only `--features prebuilt-clif-runtime` (the release build) embeds one.
        assert_eq!(
            PREBUILT_CLIF_RUNTIME.is_some(),
            cfg!(feature = "prebuilt-clif-runtime")
        );
    }

    #[test]
    fn materializes_the_embedded_bytes_under_the_cache() {
        let cache = tempfile::tempdir().unwrap();
        let (archive, first) = {
            let path =
                materialize_prebuilt_archive(cache.path(), "aarch64-apple-darwin", b"archive")
                    .expect("materializes");
            let modified = fs::metadata(&path).unwrap().modified().unwrap();
            (path, modified)
        };
        assert!(archive.starts_with(cache.path().join("clif")));
        assert!(archive.to_string_lossy().contains("aarch64-apple-darwin"));
        assert_eq!(fs::read(&archive).unwrap(), b"archive");
        // An intact entry is reused, not rewritten.
        let again = materialize_prebuilt_archive(cache.path(), "aarch64-apple-darwin", b"archive")
            .expect("reuses");
        assert_eq!(again, archive);
        assert_eq!(
            fs::metadata(&again).unwrap().modified().unwrap(),
            first,
            "a matching cache entry must not be rewritten"
        );
    }

    #[test]
    fn repairs_a_damaged_cache_entry() {
        let cache = tempfile::tempdir().unwrap();
        let archive =
            materialize_prebuilt_archive(cache.path(), "x86_64-unknown-linux-gnu", b"bytes")
                .unwrap();
        fs::write(&archive, b"damaged").unwrap();
        let repaired =
            materialize_prebuilt_archive(cache.path(), "x86_64-unknown-linux-gnu", b"bytes")
                .unwrap();
        assert_eq!(repaired, archive);
        assert_eq!(fs::read(&repaired).unwrap(), b"bytes");
    }

    #[test]
    fn different_bytes_land_under_different_names() {
        let cache = tempfile::tempdir().unwrap();
        let one =
            materialize_prebuilt_archive(cache.path(), "x86_64-unknown-linux-gnu", b"one").unwrap();
        let two =
            materialize_prebuilt_archive(cache.path(), "x86_64-unknown-linux-gnu", b"two").unwrap();
        assert_ne!(one, two);
        assert_eq!(fs::read(&one).unwrap(), b"one");
        assert_eq!(fs::read(&two).unwrap(), b"two");
    }
}
