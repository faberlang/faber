//! Path-stability re-export of the host ABI contract tables from `radix-abi`.
//!
//! Every symbol constant, enum-code family, status row, and diagnostic row —
//! together with the contracts those spellings carry — is owned by the
//! `radix-abi` leaf. This barrel adds nothing of its own; it exists so the
//! historical `radix_module::abi::host_abi::*` paths keep resolving while the
//! declarations live in one place. The renderable payload assembled over these
//! rows is built one module up: [`crate::abi::AbiPayload::current`].

pub use radix_abi::*;
