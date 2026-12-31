//! MIR well-formedness boundary between lowering/linking and execution consumers.
//!
//! Callers supply a [`crate::MirProgram`] and a coherent [`MirValidationContext`]:
//! type and symbol IDs must belong to its arenas, and referenced declaration
//! metadata must accompany the program. [`validate_program`] borrows these parts
//! and returns diagnostics; [`ValidatedMir`] consumes them and exposes a read-only
//! snapshot only after successful validation. Borrowed checks do not rebuild
//! context indexes; token constructors rebuild variant positions and derived
//! execution summaries. Type queries may populate the type arena's memo caches,
//! but no check repairs MIR, performs I/O, launches tools, or executes the program.
//!
//! `stmt` checks declarations, calls, returns, and CFG structure; `value` checks
//! computations and operands; `type_checks` handles projections and type relations;
//! `aggregate` and `intrinsic` own their operation-specific contracts. `context`
//! owns the companion metadata and `error` owns diagnostics and signatures.
//! `validator` coordinates these checks and the consuming proof-token transitions.
//!
//! Independent failures accumulate, but missing facts can stop an individual
//! check. Unresolved definition callees may defer signature checks until linking
//! or consumption. Arena bounds are assumed, not validated: invalid arena IDs can
//! panic rather than produce diagnostics. Success is not a semantic-analysis,
//! borrow-checking, runtime-safety, or target-support proof. Device-composition
//! checks require the explicit role-aware entry points; ordinary validation does
//! not infer roles. HIR-to-MIR production lives in `radix-mir-lower`; the runner
//! and native backend apply their own policies after this boundary.

mod aggregate;
mod intrinsic;
mod link;
mod stmt;
#[path = "type.rs"]
mod type_checks;
mod validator;
mod value;

/// Link-time companion metadata checks.
pub use link::*;
/// Companion type, symbol, declaration, and representation metadata from `context`.
pub use radix_mir_core::validate::context::*;
/// Validation diagnostics and callable signatures from `error`.
pub use radix_mir_core::validate::error::*;
pub(crate) use radix_mir_core::validate::{context, error};
/// Borrowed validation entry points and owned proof-token transitions from `validator`.
pub use validator::*;

// Sibling check modules import these flattened names via `use super::{...}`.
pub(crate) use validator::{
    DuplicateFunctionFinder, FunctionScope, FunctionShape, GenericTypeBindings, Validator,
    signature_from_func_sig, signature_from_function,
};

#[cfg(test)]
#[path = "../validate_test.rs"]
mod tests;

#[cfg(test)]
#[path = "../validate_ref_param_test.rs"]
mod ref_param_tests;

#[cfg(test)]
#[path = "../validate_detach_test.rs"]
mod detach_tests;

#[cfg(test)]
#[path = "aggregate_test.rs"]
mod aggregate_tests;

#[cfg(test)]
#[path = "arena_test.rs"]
mod arena_tests;

#[cfg(test)]
#[path = "encoded_bytes_test.rs"]
mod encoded_bytes_test;
#[cfg(test)]
#[path = "intrinsic_test.rs"]
mod intrinsic_tests;
#[cfg(test)]
#[path = "shaped_compare_test.rs"]
mod shaped_compare_tests;
