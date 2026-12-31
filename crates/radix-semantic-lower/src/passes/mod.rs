//! Collection and resolution passes for AST-to-HIR lowering.

pub(crate) use radix_semantic_core::passes::{import_seam, routes};

pub mod collect;
pub mod resolve;

/// Shim exposing pure helpers originally under `passes::typecheck::*` without depending on `radix-semantic-typecheck`.
pub(crate) mod typecheck {
    pub(crate) mod convert {
        pub(crate) use radix_semantic_core::passes::shared::conversion_registry_conflict_error;
    }
    pub(crate) mod complex {
        pub(crate) use radix_semantic_core::passes::shared::complex_component_issue_name;
    }
}
