//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

#[path = "."]
mod passes_air_specialize_tests {
    #[allow(unused_imports)]
    use crate::passes::air_specialize::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "air_specialize_control_test.rs"]
    mod control_tests;
    #[path = "air_specialize_policy_name_test.rs"]
    mod policy_name_tests;
    #[path = "air_specialize_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_air_unroll_tests {
    #[allow(unused_imports)]
    use crate::passes::air_unroll::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
}

#[path = "."]
mod passes_bare_numeric_family_param_tests {
    #[allow(unused_imports)]
    use crate::passes::bare_numeric_family_param::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "bare_numeric_family_param_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_compat_tests {
    #[allow(unused_imports)]
    use crate::passes::compat::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "compat_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_confusable_ident_tests {
    #[allow(unused_imports)]
    use crate::passes::confusable_ident::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "confusable_ident_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_device_helper_specialize_tests {
    #[allow(unused_imports)]
    use crate::passes::device_helper_specialize::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "device_helper_specialize_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_float_literal_fold_tests {
    #[allow(unused_imports)]
    use crate::passes::float_literal_fold::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "float_literal_fold_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_float_widen_tests {
    #[allow(unused_imports)]
    use crate::passes::float_widen::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "float_widen_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_header_comment_tests {
    #[allow(unused_imports)]
    use crate::passes::header_comment::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "header_comment_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_helper_demand_tests {
    #[allow(unused_imports)]
    use crate::passes::helper_demand::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "helper_demand_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_kernel_eligibility_pure_static_tests {
    #[allow(unused_imports)]
    use crate::passes::kernel_eligibility_pure_static::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_semantic_core::passes::kernel_eligibility_report::EligibilityReason;
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "kernel_eligibility_receiver_test.rs"]
    mod receiver_scan_tests;
}

#[path = "."]
mod passes_kernel_legality_types_tests {
    #[allow(unused_imports)]
    use crate::passes::kernel_legality_types::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
}

#[path = "."]
mod passes_kernel_requirements_tests {
    #[allow(unused_imports)]
    use crate::passes::kernel_requirements::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
}

#[path = "."]
mod passes_leading_underscore_tests {
    #[allow(unused_imports)]
    use crate::passes::leading_underscore::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "leading_underscore_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_numeric_specialize_tests {
    #[allow(unused_imports)]
    use crate::passes::numeric_specialize::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "numeric_specialize_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_prefer_membership_tests {
    #[allow(unused_imports)]
    use crate::passes::prefer_membership::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "prefer_membership_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_routes_tests {
    #[allow(unused_imports)]
    use crate::passes::routes::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "routes_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_thread_independence_tests {
    #[allow(unused_imports)]
    use crate::passes::thread_independence::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "field_lane_test.rs"]
    mod field_lane_test;
    #[path = "thread_independence_test.rs"]
    mod test;
}
