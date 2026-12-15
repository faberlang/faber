//! The frozen native-chunk ABI as seen by this backend's emitted kernel code.
//!
//! `radix-device-cpu`'s `native.rs` owns the contract: one packed argument per
//! launch binding (`#[repr(C)]` read pointer, scratch pointer, byte length,
//! element width), a three-word status record, and a lane interval passed to an
//! executor whose loop runs inside the compiled body. That crate deliberately
//! carries no compiler dependency, so this module mirrors the machine-level
//! shapes. `PackedArgRepr` and `radix-device-cpu`'s `PackedArg` are one
//! shared `#[repr(C)]` layout — equal size, alignment and field offsets,
//! pinned by a layout test in `crates/faber` — so the adapter passes each
//! call's descriptor rows through a pointer cast, with no per-call
//! conversion and no transmute.
//!
//! The entry this module declares is `unsafe extern "C" fn(lane_start, lane_end,
//! args, args_len, status_out)`: it writes `[kind, lane, detail]` to
//! `status_out` and returns void, so no struct-return convention is involved.

/// One packed launch-binding descriptor: what the body reads, its private
/// scratch for a write target, the shared byte length, and the element width
/// of a write target (0 marks a read-only argument).
///
/// Shares one frozen `#[repr(C)]` layout with
/// `radix_device_cpu::native::PackedArg` — equal size, alignment and field
/// offsets, pinned by a layout test in `crates/faber` — so a call's rows
/// pass to an entry through a pointer cast.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedArgRepr {
    /// The launch snapshot bytes reads observe.
    pub read: *const u8,
    /// The private writable copy a write target's stores land in; null when
    /// read-only.
    pub scratch: *mut u8,
    /// The byte length of both views.
    pub len: usize,
    /// The element width of a write target; 0 marks a read-only argument.
    pub element: u32,
}

/// The status word indices of the three-u32 record an entry writes.
pub const STATUS_KIND: usize = 0;
pub const STATUS_LANE: usize = 1;
pub const STATUS_DETAIL: usize = 2;

/// The kind words, identical to `radix-device-cpu`'s frozen constants.
pub const STATUS_OK: u32 = 0;
pub const STATUS_RECOVERABLE: u32 = 1;
pub const STATUS_FATAL: u32 = 2;
/// The lane word when no lane identity applies.
pub const LANE_NONE: u32 = u32::MAX;
/// A fatal access refusal (negative or out-of-range index).
pub const FATAL_BOUNDS: u32 = 1;
/// A fatal checked-arithmetic failure (narrowing, zero divisor).
pub const FATAL_ARITHMETIC: u32 = 2;
/// A fatal gather id at or past the table's leading-axis extent. The host
/// names the same fault `tensor gather id N is out of range for table rows V`.
pub const FATAL_GATHER_BOUNDS: u32 = 4;
/// A zero total weight in integer cross-entropy.
pub const FATAL_CROSS_ENTROPY_ZERO_WEIGHT: u32 = 5;

/// The compiled chunk entry's C signature. `args` points at `args_len`
/// `PackedArgRepr` rows in launch binding order; `status_out` points at three
/// writable u32 words.
pub type ChunkEntry = unsafe extern "C" fn(
    lane_start: u32,
    lane_end: u32,
    args: *const PackedArgRepr,
    args_len: usize,
    status_out: *mut u32,
);

#[cfg(test)]
#[path = "abi_test.rs"]
mod tests;
