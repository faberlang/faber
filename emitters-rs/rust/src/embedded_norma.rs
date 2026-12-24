//! Materialize the Stage-1 generated Norma source for the Rust dependency cache.
//!
//! Standalone emitters built without Stage-1 output retain inline emission.
//! The product's Stage-2 build embeds the generated source in the binary.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

include!(concat!(env!("OUT_DIR"), "/norma_embedded.rs"));

pub(crate) fn available() -> bool {
    EMBEDDED_NORMA.is_some()
}

/// Return a content-addressed source tree containing `src/lib.rs`, if bundled.
pub(crate) fn norma_crate_dir(cache_dir: &Path) -> io::Result<Option<PathBuf>> {
    EMBEDDED_NORMA
        .map(|source| materialize(cache_dir, source))
        .transpose()
}

fn materialize(cache_dir: &Path, source: &str) -> io::Result<PathBuf> {
    let digest = source
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    let root = cache_dir.join(format!("emit-rust-norma-{digest:016x}"));
    if root.join("src/lib.rs").is_file() {
        return Ok(root);
    }
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let staging = cache_dir.join(format!(
        ".emit-rust-norma-{digest:016x}.{}.{}.tmp",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        fs::create_dir_all(staging.join("src"))?;
        fs::write(staging.join("src/lib.rs"), source)?;
        fs::rename(&staging, &root)
    })();
    if written.is_err() {
        fs::remove_dir_all(&staging).ok();
        if !root.join("src/lib.rs").is_file() {
            written?;
        }
    }
    Ok(root)
}
