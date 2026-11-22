//! Test host for addressable-expression and nullable-place lowering.
//!
//! `radix_mir_lower::lower::place` owns projection construction using the function builder's
//! bindings, analyzed types, interner, and proven-index facts. Place construction may emit
//! temporaries and CFG operations; failure does not roll those back, and deferred writebacks
//! must be completed by the calling lowerer. This test-only adapter hosts the companion tests
//! without executing those operations or validating the result. Expression
//! dispatch and final error rejection remain with `radix-mir-lower`.
//!
//! A returned place may describe temporary payload storage rather than a write-through source
//! location. Keep aliases acyclic and finish the caller's pending writebacks after mutation.
//! Nested optional results distinguish an inapplicable specialization from failure after it was
//! selected; fallback is valid only for the former. Bounds, borrow legality, and nullability
//! are upstream facts, not proofs established by these place-building helpers.

#[cfg(test)]
#[path = "place_test.rs"]
mod tests;
