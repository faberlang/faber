//! Optional in-process emitter runtime cache providers for external corpus builds.
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Cache callbacks registered by a bundled distribution.
pub struct RuntimeCache {
    pub c: fn(
        &Path,
        &mut dyn FnMut(&mut std::process::Command) -> Option<(bool, Vec<u8>, Vec<u8>)>,
    ) -> Option<(PathBuf, Option<PathBuf>)>,
    pub invalidate_c: fn(&Path, &Path),
    pub go: fn() -> Option<PathBuf>,
    pub rust_norma: fn(&Path) -> Option<PathBuf>,
}

static PROVIDER: OnceLock<RuntimeCache> = OnceLock::new();

/// Register the distribution's cache providers before running the CLI.
pub fn register(provider: RuntimeCache) {
    PROVIDER.get_or_init(|| provider);
}

/// Return the optional provider; bare and plugin-only CLIs have none.
pub fn provider() -> Option<&'static RuntimeCache> {
    PROVIDER.get()
}
