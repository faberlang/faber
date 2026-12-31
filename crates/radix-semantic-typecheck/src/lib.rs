//! HIR typechecking pass for Radix.

pub use radix_semantic_core::*;

pub mod lower {
    pub use radix_semantic_core::passes::policy_domain;
    pub use radix_semantic_core::passes::shared::{CommaHeadCoordMeta, INCLUSION_GLYPH_MARKER};
}

pub mod passes {
    pub use crate::typecheck;
    pub use radix_semantic_core::passes::*;

    pub mod statics {
        pub use radix_semantic_core::passes::shared::{
            apply_float_store_policy, check_float_domain, float_store_error, float_store_verdict,
            max_def_id, max_hir_id,
        };
    }

    pub mod resolve {
        pub use radix_semantic_core::passes::shared::is_integer_intervallum_bound;
    }

    pub mod callable_discipline {
        pub use radix_semantic_core::passes::shared::{
            CallableCoercionObligation, CallableDiscipline, CallableDisciplineReport, CallableKey,
            Discipline,
        };
    }

    pub mod thread_independence {
        pub use radix_semantic_core::passes::shared::is_inlinable_kernel;
    }

    pub mod kernel_legality {
        pub use radix_semantic_core::passes::shared::{
            is_allowed_device_method, struct_def_from_type,
        };
    }
}

pub mod typecheck;
