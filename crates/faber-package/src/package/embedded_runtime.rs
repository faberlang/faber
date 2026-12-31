//! Embedded standard-library interfaces and materialized runtime support sources.
//!
//! Norma is decoded once into memory. It is never extracted into the runtime cache.
//!
//! `build.rs` supplies a sorted table of repository-relative paths and bytes, plus a content
//! digest. Its configured roots include target runtimes and their ABI/native-leaf support.
//! Absent optional roots are not embedded. This module
//! extracts that trusted table, while `runtime_sources.rs`, target builders, and `library.rs`
//! decide which paths they require. It does not compile sources or launch tools.
//!
//! A completion marker publishes a finished extraction under a digest-named directory. Reuse
//! checks only that the marker is a file, not its contents or the extracted files' integrity.
//! I/O failures report the cache directory tried and underlying `io::Error` through
//! `try_embedded_runtime_root` unless a concurrent caller has published one; `embedded_runtime_root`
//! collapses errors to `None` for callers that do not surface extraction causes. Extraction uses
//! separate staging directories; callers own diagnostics for failure to obtain a ready tree.
//! The build-time FNV-1a digest is a content-derived cache key, not an authentication guarantee.
//! Generated relative paths and the selected cache parent are trusted: this is not an archive
//! extractor for untrusted input, nor does it confine symlinks already present in the cache.

use flate2::read::GzDecoder;
use std::fmt;
use std::fs;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use faber_stdlib_bundle::STDLIB_INTERFACE_GZ;

/// Decode the build-matched Norma interface bundle once per process.
pub fn stdlib_bundle() -> &'static radix_program::stdlib_bundle::StdlibBundle {
    static BUNDLE: OnceLock<radix_program::stdlib_bundle::StdlibBundle> = OnceLock::new();
    BUNDLE.get_or_init(|| {
        let mut bytes = Vec::new();
        if let Err(error) = GzDecoder::new(STDLIB_INTERFACE_GZ).read_to_end(&mut bytes) {
            eprintln!("error: failed to decode embedded Norma gzip archive: {error}");
            crate::exit_status::exit_software();
        }
        match postcard::from_bytes(&bytes) {
            Ok(bundle) => bundle,
            Err(error) => {
                eprintln!("error: failed to decode embedded Norma interface bundle: {error}");
                crate::exit_status::exit_software();
            }
        }
    })
}

// `build.rs` supplies EMBEDDED_RUNTIME_ARCHIVE_GZ (gzip-compressed framed archive)
// and EMBEDDED_RUNTIME_DIGEST as the cache key.
// Generated paths must be relative and remain beneath the extraction root when joined.
include!(concat!(env!("OUT_DIR"), "/runtime_embedded.rs"));

/// Publication marker written after all embedded payload files, before the directory rename.
const COMPLETE_MARKER: &str = ".faber-runtime-complete";

/// Failure to materialize the embedded runtime table into the selected cache directory.
#[derive(Debug)]
pub struct EmbeddedRuntimeError {
    /// Cache directory path that extraction attempted to create or write into.
    pub cache_dir: PathBuf,
    /// Underlying filesystem I/O failure.
    pub source: io::Error,
}

impl fmt::Display for EmbeddedRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "failed to extract embedded runtime into {}: {}",
            self.cache_dir.display(),
            self.source
        )
    }
}

impl std::error::Error for EmbeddedRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Return the build-time FNV-1a content digest keying the embedded runtime tree.
pub fn embedded_runtime_digest() -> &'static str {
    EMBEDDED_RUNTIME_DIGEST
}

/// Return the digest-named support-source root, extracting it into `cache_dir()` if needed,
/// or return the cache directory tried and the underlying I/O error.
///
/// `Ok` proves only that the completion marker is a file. A particular target's runtime may
/// be absent from the embedded table, so consumers must check their required paths separately.
/// The cache is not rehashed or repaired on reuse. Directory creation, file writes, and rename
/// are possible on a miss; `Err` carries the cache directory tried and the I/O failure without
/// printing a diagnostic. Readiness follows filesystem metadata (including symlinks); it does
/// not prove that the tree is unmodified.
pub fn try_embedded_runtime_root() -> Result<PathBuf, EmbeddedRuntimeError> {
    try_embedded_runtime_root_in(&cache_dir())
}

/// Return the digest-named support-source root, extracting it into `cache_dir()` if needed.
///
/// Convenience wrapper over [`try_embedded_runtime_root`] that collapses extraction failures to
/// `None` for callers that do not surface cache-extraction diagnostics.
pub fn embedded_runtime_root() -> Option<PathBuf> {
    try_embedded_runtime_root().ok()
}

/// Resolve or extract a root under an explicit cache parent without changing process environment.
/// An existing marker short-circuits all writes; an unmarked destination is not treated as ready.
fn try_embedded_runtime_root_in(parent: &Path) -> Result<PathBuf, EmbeddedRuntimeError> {
    let root = parent.join(format!("faber-runtime-{EMBEDDED_RUNTIME_DIGEST}"));
    if root.join(COMPLETE_MARKER).is_file() {
        return Ok(root);
    }
    if let Err(source) = materialize(parent, &root) {
        return Err(EmbeddedRuntimeError {
            cache_dir: parent.to_path_buf(),
            source,
        });
    }
    if root.join(COMPLETE_MARKER).is_file() {
        Ok(root)
    } else {
        Err(EmbeddedRuntimeError {
            cache_dir: parent.to_path_buf(),
            source: io::Error::new(
                io::ErrorKind::NotFound,
                format!("completion marker missing under {}", root.display()),
            ),
        })
    }
}

#[cfg(test)]
fn embedded_runtime_root_in(parent: &Path) -> Option<PathBuf> {
    try_embedded_runtime_root_in(parent).ok()
}

/// Select the shared Faber cache parent without creating it or testing writability.
///
/// Uses nonempty `XDG_CACHE_HOME/faber`, then `HOME/.cache/faber` (or `LOCALAPPDATA/faber` /
/// `USERPROFILE/.cache/faber` on Windows), then the platform temporary directory's `faber` child.
/// Environment values are used as paths without canonicalization; an unwritable selected
/// directory does not trigger a fallback to the next candidate.
pub fn cache_dir() -> PathBuf {
    let nonempty = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(dir) = nonempty("XDG_CACHE_HOME") {
        return PathBuf::from(dir).join("faber");
    }
    if let Some(home) = nonempty("HOME") {
        return PathBuf::from(home).join(".cache").join("faber");
    }
    #[cfg(windows)]
    if let Some(local) = nonempty("LOCALAPPDATA") {
        return PathBuf::from(local).join("faber");
    }
    #[cfg(windows)]
    if let Some(profile) = nonempty("USERPROFILE") {
        return PathBuf::from(profile).join(".cache").join("faber");
    }
    std::env::temp_dir().join("faber")
}

/// Stage a complete table beside `root`, then publish it with a directory rename.
///
/// No reader is directed to the partially written staging tree. On write or rename failure,
/// discard staging best-effort and accept an already marked destination as a concurrent winner.
/// Otherwise return the original I/O error; no in-place repair of an unmarked root is attempted.
/// There is no fsync or crash-durability guarantee. Successful concurrent publication suppresses
/// the losing caller's I/O error; the marker, not the loser having written every file, is decisive.
fn materialize(parent: &Path, root: &Path) -> io::Result<()> {
    // Unique per call: concurrent callers in one process (parallel tests,
    // threads) must not share, write into, or discard each other's staging.
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(parent)?;
    // The sequence only distinguishes names; it does not publish memory to other threads.
    // Readiness is established by the completed directory rename and marker on the filesystem.
    let staging = parent.join(format!(
        ".faber-runtime-{EMBEDDED_RUNTIME_DIGEST}.{}.{}.tmp",
        std::process::id(),
        STAGING_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    discard_staging(&staging);
    let written = write_table(&staging).and_then(|()| fs::rename(&staging, root));
    if written.is_err() {
        discard_staging(&staging);
        // Another caller completed first: use its directory.
        if root.join(COMPLETE_MARKER).is_file() {
            return Ok(());
        }
    }
    written
}

/// Remove a staging directory on a best-effort basis. The directory is usually
/// absent, and a failed removal only leaves a stale temp dir; neither changes
/// the materialize outcome, which is decided by the write and the rename.
fn discard_staging(staging: &Path) {
    fs::remove_dir_all(staging).ok();
}

/// Stream every `(relative_path, payload)` entry out of the compressed embedded runtime archive.
fn for_each_embedded_runtime_entry(
    mut visit: impl FnMut(&str, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    let mut reader = io::BufReader::new(GzDecoder::new(EMBEDDED_RUNTIME_ARCHIVE_GZ));
    let mut count_buf = [0u8; 4];
    reader.read_exact(&mut count_buf)?;
    let count = u32::from_le_bytes(count_buf);
    let mut path_buf = Vec::new();
    let mut payload_buf = Vec::new();
    for _ in 0..count {
        let mut path_len_buf = [0u8; 4];
        reader.read_exact(&mut path_len_buf)?;
        let path_len = usize::try_from(u32::from_le_bytes(path_len_buf)).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "embedded runtime path length overflow",
            )
        })?;
        path_buf.resize(path_len, 0);
        reader.read_exact(&mut path_buf)?;
        let relative = std::str::from_utf8(&path_buf).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("embedded runtime path is not UTF-8: {err}"),
            )
        })?;
        let mut payload_len_buf = [0u8; 8];
        reader.read_exact(&mut payload_len_buf)?;
        let payload_len = usize::try_from(u64::from_le_bytes(payload_len_buf)).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "embedded runtime payload length overflow",
            )
        })?;
        payload_buf.resize(payload_len, 0);
        reader.read_exact(&mut payload_buf)?;
        visit(relative, &payload_buf)?;
    }
    Ok(())
}

/// Write trusted generated paths verbatim and add the completion marker last.
///
/// The caller owns this staging directory. Partial writes propagate an I/O error for caller
/// cleanup; no per-file rollback or path sanitization is performed here. Payload bytes are
/// copied verbatim, and the marker contains the digest text without a newline. File permissions
/// are left to filesystem defaults and the process umask; executable bits are not restored.
fn write_table(dir: &Path) -> io::Result<()> {
    for_each_embedded_runtime_entry(|relative, bytes| {
        let path = dir.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, bytes)
    })?;
    fs::write(dir.join(COMPLETE_MARKER), EMBEDDED_RUNTIME_DIGEST)
}

#[cfg(test)]
#[path = "embedded_runtime_test.rs"]
mod tests;

/// Identity of the in-memory provider for persistent compiler caches.
pub fn stdlib_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| handroll::sha256_hex(STDLIB_INTERFACE_GZ))
}
