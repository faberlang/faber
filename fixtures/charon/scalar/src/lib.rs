//! Tiny pure-scalar Rust fixture for Charon LLBC provenance testing.

/// Adds two signed 32-bit integers using standard checked/wrapping operator
/// semantics governed by rustc overflow-checks.
pub fn add_pair(a: i32, b: i32) -> i32 {
    a + b
}

/// Clamps an unsigned byte into the inclusive interval [lo, hi].
pub fn clamp_u8(x: u8, lo: u8, hi: u8) -> u8 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
