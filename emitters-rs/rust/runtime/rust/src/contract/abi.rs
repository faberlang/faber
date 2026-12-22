//! Faber runtime package copy of the Radix-owned ABI status constants used by
//! the runtime carriers.
//!
//! Authority: `radix-abi` (the compiler-owned C ABI authority for the
//! `FaberRtStatusV1` status codes). The runtime package is a standalone public
//! crate, so status codes are committed here as faithful copies of the
//! authority values.
//!
//! KEEP IN SYNC: `radix/crates/radix-abi` `STATUS_*` code rows.

/// Stable C ABI status carrier (mirror of `radix-abi`
/// `FaberRtStatusV1`): `code` is the status discriminator.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaberRtStatusV1 {
    pub code: i32,
}

impl FaberRtStatusV1 {
    #[must_use]
    pub const fn is_ok(self) -> bool {
        self.code == STATUS_OK.code
    }
}

/// Status 0 — the happy path (success payload follows).
pub const STATUS_OK: FaberRtStatusV1 = FaberRtStatusV1 { code: 0 };

/// Status 5 — the failable error channel (typed `ReturnError` payload).
pub const STATUS_FALLIBLE: FaberRtStatusV1 = FaberRtStatusV1 { code: 5 };
