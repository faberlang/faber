//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

#[path = "."]
mod passes_typecheck_ops_compare_tests {
    #[allow(unused_imports)]
    use crate::passes::typecheck::ops::compare::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::test_support;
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
    #[path = "compare_test.rs"]
    mod compare_test;
}

#[path = "."]
mod passes_typecheck_ops_glyphs_tests {
    #[allow(unused_imports)]
    use crate::passes::typecheck::ops::glyphs::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::test_support;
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
    #[path = "glyphs_test.rs"]
    mod glyphs_test;
}

#[path = "."]
mod passes_typecheck_ops_numeric_tests {
    #[allow(unused_imports)]
    use crate::passes::typecheck::ops::numeric::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::test_support;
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
    #[path = "numeric_test.rs"]
    mod numeric_test;
}

#[path = "."]
mod passes_typecheck_ops_operands_tests {
    #[allow(unused_imports)]
    use crate::passes::typecheck::ops::operands::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::test_support;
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
    #[path = "operands_test.rs"]
    mod operands_test;
}

#[path = "."]
mod passes_typecheck_ops_shaped_compare_tests {
    #[allow(unused_imports)]
    use crate::passes::typecheck::ops::shaped_compare::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::test_support;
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
    #[path = "shaped_compare_test.rs"]
    mod shaped_compare_tests;
}
