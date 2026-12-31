//! Pre-compressed Norma standard-library interface bundle generated at build time.

/// Gzip-compressed postcard image of `radix_program::stdlib_bundle::StdlibBundle`.
pub static STDLIB_INTERFACE_GZ: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/stdlib_interface.postcard.gz"));
