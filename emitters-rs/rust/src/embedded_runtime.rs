//! Writes the embedded `faber` Rust runtime out as a source tree for Cargo.
//!
//! `build.rs` supplies the files and a digest of them. The tree lives in a
//! cache directory named by that digest, so each runtime version has its own
//! and an existing one is reused.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

include!(concat!(env!("OUT_DIR"), "/runtime_embedded.rs"));

/// Written after every file, so a tree that has it is whole.
const COMPLETE_MARKER: &str = ".faber-runtime-complete";

/// The `faber` crate's directory under `cache_dir`, extracted if it isn't there.
///
/// # Errors
///
/// Returns the I/O error if the tree cannot be written.
pub(crate) fn runtime_crate_dir(cache_dir: &Path) -> io::Result<PathBuf> {
    let root = cache_dir.join(format!("emit-rust-runtime-{EMBEDDED_RUNTIME_DIGEST}"));
    let ready = || root.join(COMPLETE_MARKER).is_file();
    if !ready() {
        // A build that runs at the same time may publish the tree first.
        if let Err(error) = extract(cache_dir, &root)
            && !ready()
        {
            return Err(error);
        }
    }
    Ok(root.join("runtime").join("rust"))
}

/// Write the tree beside `root`, then publish it with a rename.
fn extract(cache_dir: &Path, root: &Path) -> io::Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let staging = cache_dir.join(format!(
        ".emit-rust-runtime-{EMBEDDED_RUNTIME_DIGEST}.{}.{}.tmp",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let written = write_files(&staging).and_then(|()| fs::rename(&staging, root));
    if written.is_err() {
        fs::remove_dir_all(&staging).ok();
    }
    written
}

fn write_files(dir: &Path) -> io::Result<()> {
    for (relative, bytes) in EMBEDDED_RUNTIME {
        let path = dir.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, bytes)?;
    }
    fs::write(dir.join(COMPLETE_MARKER), EMBEDDED_RUNTIME_DIGEST)
}

#[cfg(test)]
#[path = "embedded_runtime_test.rs"]
mod tests;
