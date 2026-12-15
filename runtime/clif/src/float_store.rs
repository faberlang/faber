//! Shortest round-trip decimal formatting with ties-to-even for recoverable
//! float-store error messages.
//!
//! Shared from `radix-runtime-contract::float_store` so compiler emitters and
//! the host CLIF runtime agree byte-for-byte.

pub(crate) use radix_runtime_contract::float_store::format_float_store_g;
