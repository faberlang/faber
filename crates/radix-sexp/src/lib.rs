//! Canonical S-expression value model, bounded reader/printer, and BFAB v1 binary codec.
//!
//! This crate is the workspace's wire substrate for S-expression text and BFAB v1 containers.
//! It owns only [`sexp`] and [`bfab`] and depends solely on [`handroll`] for SHA-256 digests
//! (and JSON vector parsing in tests). It has no IR, diagnostics, or filesystem policy.

/// Bounded BFAB v1 binary container and S-expression token-stream codec.
pub mod bfab;
/// Canonical S-expressions read with bounded depth and printed deterministically.
pub mod sexp;
