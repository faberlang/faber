//! Reserved module for MIR target-capability APIs; currently contains no items.
//!
//! This module performs no classification, validation, or I/O and establishes no
//! lowerability guarantee. General MIR well-formedness belongs to `crate::validate`;
//! device-specific admission and capability gaps live in `crate::device`. A validated
//! program can still be outside a consumer's implemented subset. Consult that
//! consumer's entry point rather than treating this empty module as a shared gate.
