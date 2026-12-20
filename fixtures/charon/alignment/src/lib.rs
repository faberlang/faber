//! Small public Rust alignment fixture for unsigned 32- and 64-bit offsets.

/// Rounds `offset` up to the next multiple of `align`.
///
/// Division by zero when `align == 0` and arithmetic overflow when rounding
/// past `u32::MAX` trap under checked overflow semantics.
pub fn align_up_u32(offset: u32, align: u32) -> u32 {
    let rem = offset % align;
    if rem != 0 {
        offset + (align - rem)
    } else {
        offset
    }
}

/// Rounds `offset` up to the next multiple of `align`.
///
/// Division by zero when `align == 0` and arithmetic overflow when rounding
/// past `u64::MAX` trap under checked overflow semantics.
pub fn align_up_u64(offset: u64, align: u64) -> u64 {
    let rem = offset % align;
    if rem != 0 {
        offset + (align - rem)
    } else {
        offset
    }
}
