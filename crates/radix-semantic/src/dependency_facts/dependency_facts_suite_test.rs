//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

#[path = "."]
mod dependency_facts_tests {
    #[allow(unused_imports)]
    use crate::dependency_facts::*;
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
    #[path = "callables_soundness_test.rs"]
    mod callables_soundness_tests;
    #[path = "callables_test.rs"]
    mod callables_tests;
    #[path = "routes_soundness_test.rs"]
    mod routes_soundness_tests;
    #[path = "routes_test.rs"]
    mod routes_tests;
    #[path = "dependency_facts_soundness_test.rs"]
    mod soundness_tests;
    #[path = "dependency_facts_test.rs"]
    mod tests;
    #[path = "type_refs_soundness_test.rs"]
    mod type_refs_soundness_tests;
    #[path = "type_refs_test.rs"]
    mod type_refs_tests;
}
