//! Reserved module path; no capability records or classifiers are defined here.
//!
//! The shared `CapabilityGap` and `Lowerability` vocabulary is owned by
//! `radix-types` in `vocabulary.rs` and re-exported as [`crate::CapabilityGap`] and
//! [`crate::Lowerability`], not through this module. Target consumers own the checks
//! that produce those verdicts; for example, `radix-mir-clif` implements its native
//! subset classifier in `src/capability.rs` before emission.
//!
//! MIR well-formedness remains the separate responsibility of [`crate::validate`].
//! A lowerability verdict does not replace its matching program and validation
//! context or prove that a backend is built, emission will succeed, or a host can
//! execute the result. This empty module accepts no input, establishes no invariant,
//! and has no diagnostics, allocation, I/O, or execution effects.
