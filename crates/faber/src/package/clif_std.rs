//! Linked Norma symbols and the matching archive for native CLIF builds.
//!
//! The build script generates both from the same set of successfully emitted
//! functions. Consumers must check membership before replacing a MIR body.

include!(concat!(env!("OUT_DIR"), "/clif_std_prebuilt.rs"));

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
