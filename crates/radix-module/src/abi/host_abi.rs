//! Compatibility re-export of compiler-owned host ABI names and integer codes.
//!
//! `radix_abi` owns the declarations, row order, and per-operation contracts; this module adds
//! no tables or validation. Reading an export performs no I/O and does not establish that a host
//! implements the named operation. Call signatures and runtime layouts belong to their consumers.
//!
//! [`crate::abi::AbiPayload::current`] selects a renderable subset of these exports. That subset
//! is not the complete ABI table surface; consult `radix_abi` for the declarations themselves.

/// Preserve the host-contract import path without copying its declarations.
///
/// Symbol spellings, raw wire aliases, status codes, and diagnostic lookup retain the contracts
/// documented by `radix_abi`; re-exporting them neither calls a host nor checks compatibility.
pub use radix_abi::*;
