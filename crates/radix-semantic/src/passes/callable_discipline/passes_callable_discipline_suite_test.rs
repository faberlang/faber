//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

#[allow(unused_imports)]
use crate::passes::callable_discipline::{fixed_point, signatures};

#[path = "."]
mod passes_callable_discipline_facts_tests {
    #[allow(unused_imports)]
    use crate::passes::callable_discipline::facts::*;
    #[allow(unused_imports)]
    use crate::passes::callable_discipline::fixed_point::{CallableFacts, CallableKey};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::DiagnosticId;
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
    #[path = "facts_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_callable_discipline_signatures_tests {
    #[allow(unused_imports)]
    use crate::passes::callable_discipline::signatures::*;
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::DiagnosticId;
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
    #[path = "signatures_test.rs"]
    mod tests;
}
