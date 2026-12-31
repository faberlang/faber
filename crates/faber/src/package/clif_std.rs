//! Linked Norma symbols and the matching archive for native CLIF builds.
//!
//! The `faber-clif-std` crate builds both from the same set of successfully
//! emitted functions when `prebuilt-clif-runtime` is enabled. Consumers must
//! check membership before replacing a MIR body.

#[cfg(feature = "prebuilt-clif-runtime")]
pub(crate) use faber_clif_std::{PREBUILT_CLIF_STD, signatures, symbols};

#[cfg(not(feature = "prebuilt-clif-runtime"))]
pub(crate) static PREBUILT_CLIF_STD: Option<(&str, &[u8])> = None;

#[cfg(not(feature = "prebuilt-clif-runtime"))]
pub(crate) fn symbols() -> Vec<(&'static str, *const u8)> {
    Vec::new()
}

#[cfg(not(feature = "prebuilt-clif-runtime"))]
pub(crate) fn signatures() -> &'static [(&'static str, &'static str)] {
    &[]
}

/// Runtime imports and the linked Norma functions available to the JIT.
pub(crate) fn runtime_symbols() -> Vec<(&'static str, *const u8)> {
    let mut entries = crate::faber_rt_clif::runtime_symbols();
    entries.extend(symbols());
    entries
}

pub(crate) fn install() {
    if PREBUILT_CLIF_STD.is_none() {
        return;
    }
    static INSTALLED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INSTALLED.get_or_init(|| {
        radix_mir_clif::install_norma_symbols(signatures()).expect("install linked Norma symbols");
    });
}
