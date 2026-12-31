//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

#[path = "."]
mod builtins_error_tests {
    #[allow(unused_imports)]
    use crate::builtins::error::*;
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
    #[path = "error_test.rs"]
    mod erratum_test;
}

#[path = "."]
mod builtins_faults_tests {
    #[allow(unused_imports)]
    use crate::builtins::faults::*;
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
    #[path = "faults_test.rs"]
    mod faults_test;
}

#[path = "."]
mod builtins_frame_types_tests {
    #[allow(unused_imports)]
    use crate::builtins::frame_types::*;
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
    #[path = "frame_usage_budget_test.rs"]
    mod frame_usage_budget_test;
}

#[path = "."]
mod builtins_trapped_tests {
    #[allow(unused_imports)]
    use crate::builtins::trapped::*;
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
    #[path = "trapped_test.rs"]
    mod trapped_test;
}
