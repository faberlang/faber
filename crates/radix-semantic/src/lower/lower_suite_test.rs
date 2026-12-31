//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

#[path = "."]
mod lower_annotation_tests {
    #[allow(unused_imports)]
    use crate::lower::annotation::*;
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
    #[path = "annotation_test.rs"]
    mod annotation_test;
}

#[path = "."]
mod lower_decl_tests {
    #[allow(unused_imports)]
    use crate::lower::decl::*;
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
    #[path = "decl_test.rs"]
    mod decl_test;
}

#[path = "."]
mod lower_tests {
    #[allow(unused_imports)]
    use crate::lower::*;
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
    #[path = "ascribed_literal_test.rs"]
    mod ascribed_literal_test;
    #[path = "authored_form_test.rs"]
    mod authored_form_test;
    #[path = "construct_test.rs"]
    mod construct_test;
    #[path = "destructure_test.rs"]
    mod destructure_test;
    #[path = "discarded_pure_expression_test.rs"]
    mod discarded_pure_expression_test;
    #[path = "dotted_receiver_test.rs"]
    mod dotted_receiver_test;
    #[path = "for_conversion_test.rs"]
    mod for_conversion_test;
    #[path = "generic_alias_test.rs"]
    mod generic_alias_test;
    #[path = "generic_float_param_test.rs"]
    mod generic_float_param_test;
    #[path = "hoisted_callable_param_test.rs"]
    mod hoisted_callable_param_test;
    #[path = "implied_range_test.rs"]
    mod implied_range_test;
    #[path = "import_clause_retired_test.rs"]
    mod import_clause_retired_test;
    #[path = "io_form_console_stand_in_test.rs"]
    mod io_form_console_stand_in_test;
    #[path = "io_form_deprecated_test.rs"]
    mod io_form_deprecated_test;
    #[path = "pattern_import_test.rs"]
    mod pattern_import_test;
    #[path = "policy_slot_choices_test.rs"]
    mod policy_slot_choices_test;
    #[path = "policy_word_list_test.rs"]
    mod policy_word_list_test;
    #[path = "radical_glyph_test.rs"]
    mod radical_glyph_test;
    #[path = "ranged_size_bound_test.rs"]
    mod ranged_size_bound_test;
    #[path = "regex_literal_test.rs"]
    mod regex_literal_test;
    #[path = "signed_pattern_test.rs"]
    mod signed_pattern_test;
    #[path = "size_decl_test.rs"]
    mod size_decl_test;
    #[path = "sort_key_tuple_test.rs"]
    mod sort_key_tuple_test;
    #[path = "template_holes_test.rs"]
    mod template_holes_test;
    #[path = "type_algebra_test.rs"]
    mod type_algebra_test;
}

#[path = "."]
mod lower_types_tests {
    #[allow(unused_imports)]
    use crate::lower::types::*;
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
