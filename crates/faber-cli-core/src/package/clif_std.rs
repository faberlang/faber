//! Linked Norma symbols and the matching archive for native CLIF builds.
//!
//! Registered at startup by the outer `faber` facade when `prebuilt-clif-runtime`
//! is enabled so `faber-cli-core` stays decoupled from `faber-clif-std`.

use std::sync::OnceLock;

struct PrebuiltClifStdProvider {
    prebuilt: Option<(&'static str, &'static [u8])>,
    symbols: fn() -> Vec<(&'static str, *const u8)>,
    signatures: fn() -> &'static [(&'static str, &'static str)],
}

static PROVIDER: OnceLock<PrebuiltClifStdProvider> = OnceLock::new();

/// Register the build-time precompiled Norma CLIF archive and symbol tables.
#[doc(hidden)]
pub fn register_prebuilt_clif_std(
    prebuilt: Option<(&'static str, &'static [u8])>,
    symbols: fn() -> Vec<(&'static str, *const u8)>,
    signatures: fn() -> &'static [(&'static str, &'static str)],
) {
    drop(PROVIDER.set(PrebuiltClifStdProvider {
        prebuilt,
        symbols,
        signatures,
    }));
}

pub(crate) fn prebuilt_clif_std() -> Option<(&'static str, &'static [u8])> {
    PROVIDER.get().and_then(|provider| provider.prebuilt)
}

pub(crate) fn symbols() -> Vec<(&'static str, *const u8)> {
    PROVIDER
        .get()
        .map_or_else(Vec::new, |provider| (provider.symbols)())
}

pub(crate) fn signatures() -> &'static [(&'static str, &'static str)] {
    PROVIDER
        .get()
        .map_or(&[], |provider| (provider.signatures)())
}

/// Runtime imports and the linked Norma functions available to the JIT.
pub(crate) fn runtime_symbols() -> Vec<(&'static str, *const u8)> {
    install();
    let mut table = faber_rt_clif::runtime_symbols();
    table.extend(symbols());
    table
}

pub(crate) fn install() {
    if prebuilt_clif_std().is_none() {
        return;
    }
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        if let Err(err) = radix_mir_clif::install_norma_symbols(signatures()) {
            eprintln!("warning: linked Norma symbols unavailable: {err}");
        }
    });
}
