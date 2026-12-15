//! Intentionally empty.
//!
//! The companion/primal f64 evaluators and finite-difference constants this
//! file used to carry were dead in this crate (every item failed the
//! `dead_code` lint under `cargo check -p radix-air --tests`): the reverse-ad
//! test suites that drive them live in `radix-air-bridge`, which keeps the
//! live copy at `crates/radix-air-bridge/src/reverse_ad_test_support.rs` —
//! a `#[cfg(test)]` module here is invisible across the crate boundary.
//! The file stays (empty) because the `#[path]` module declaration in
//! `reverse_ad/mod.rs` still points at it.
