//! MIR-free AIR AST and the independent reference executor.
//!
//! Package `radix-air-nodes` is the structural independence boundary for the
//! device-path oracle evidence (defect-audit P0-1): its dependency set is
//! `{handroll, radix-hir, radix-lexer, radix-sexp, radix-types}` only, so the AIR AST
//! (`nodes`), the independent reference (`independent_reference`), and the AIR
//! S-expression envelope (`sexp`) cannot name the MIR crate, the AIR→MIR
//! bridge, or anything owned by the AIR production crate — a violation is an
//! unresolvable-name compile error, not a silently passing substring guard.
//!
//! `radix-air` re-exports both modules as `crate::nodes` /
//! `crate::independent_reference` for path stability, so intra-crate consumers
//! and the `radix_module::air` façade surface do not churn.

pub mod independent_reference;
pub mod nodes;
pub mod sexp;

// Types shared by AIR nodes and consumers of the AIR interface.
pub use nodes::{
    AirCompanionLink, AirForwardOriginFacts, AirOriginRole, AirUnrollOrigin, binding_forward_role,
    function_forward_role, resolve_companion_link, resolve_vjp_origin,
};
pub use radix_hir::{DefId, HirParamMode};
pub use radix_lexer::{Interner, Span};

#[cfg(test)]
#[path = "scope_allocations_test.rs"]
pub(crate) mod scope_allocations_test;
