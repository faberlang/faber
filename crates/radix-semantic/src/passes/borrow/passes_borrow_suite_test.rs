//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

#[path = "."]
mod passes_borrow_tests {
    #[allow(unused_imports)]
    use crate::passes::borrow::*;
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
    #[path = "alias_test.rs"]
    mod alias_test;
}
