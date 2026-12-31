//! Test-suite wiring hub preserving companion `*_test.rs` modules after the crate split.

pub use radix_semantic_typecheck::typecheck::*;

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
use radix_lexer::{Interner, Span, Symbol};
#[allow(unused_imports)]
use radix_target::Target;
#[allow(unused_imports)]
use std::collections::{BTreeMap, BTreeSet};

#[path = "test_support.rs"]
pub mod test_support;

#[path = "."]
mod passes_typecheck_access_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::access::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "static_field_read_test.rs"]
    mod static_field_read_test;
}

#[path = "."]
mod passes_typecheck_complex_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::complex::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "complex_generic_test.rs"]
    mod complex_generic_test;
    #[path = "complex_tensor_bytes_test.rs"]
    mod complex_tensor_bytes_test;
}

#[path = "."]
mod passes_typecheck_control_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::control::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
}

#[path = "."]
mod passes_typecheck_generic_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::generic::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
}

#[path = "."]
mod passes_typecheck_index_infer_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_semantic_typecheck::typecheck::index_infer::*;
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
}

#[path = "."]
mod passes_typecheck_integer_range_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::integer_range::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "exact_range_retention_test.rs"]
    mod exact_range_retention_test;
}

#[path = "."]
mod passes_typecheck_intrinsic_arg_markers_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::intrinsic_arg_markers::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "intrinsic_arg_markers_test.rs"]
    mod intrinsic_arg_markers_test;
}

#[path = "."]
mod passes_typecheck_intrinsics_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::intrinsics::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "intrinsics_attention_test.rs"]
    mod attention_policy_tests;
    #[path = "intrinsic_lifecycle_test.rs"]
    mod intrinsic_lifecycle_tests;
    #[path = "intrinsics_test.rs"]
    mod intrinsic_method_tests;
    #[path = "list_join_test.rs"]
    mod list_join_tests;
}

#[path = "."]
mod passes_typecheck_intrinsics_tensor_topk_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::intrinsics_tensor_topk::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "intrinsics_tensor_topk_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_typecheck_intrinsics_word_bit_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::intrinsics_word_bit::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "intrinsics_word_bit_test.rs"]
    mod tests;
}

#[path = "."]
mod passes_typecheck_lockstep_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::lockstep::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "lockstep_range_test.rs"]
    mod range_tests;
}

#[allow(unused_imports)]
use crate::{
    DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
    SemanticParamMode, Type, TypeId, TypeTable,
};
#[allow(unused_imports)]
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
#[path = "access_operand_test.rs"]
mod access_operand_test;
#[path = "aggregate_compare_test.rs"]
mod aggregate_compare_test;
#[path = "alias_transparency_test.rs"]
mod alias_transparency_test;
#[path = "applied_nullable_fields_test.rs"]
mod applied_nullable_fields_test;
#[path = "argmax_test.rs"]
mod argmax_test;
#[path = "ascii_cursor_test.rs"]
mod ascii_cursor_test;
#[path = "ascii_index_test.rs"]
mod ascii_index_test;
#[path = "ascription_optional_slot_test.rs"]
mod ascription_optional_slot_test;
#[path = "assoc_size_witness_test.rs"]
mod assoc_size_witness_test;
#[path = "at_read_test.rs"]
mod at_read_test;
#[path = "axis_marker_test.rs"]
mod axis_marker_test;
#[path = "axis_reduction_generic_test.rs"]
mod axis_reduction_generic_test;
#[path = "axis_reduction_multi_test.rs"]
mod axis_reduction_multi_test;
#[path = "axis_sugar_test.rs"]
mod axis_sugar_test;
#[path = "bits_conversion_test.rs"]
mod bits_conversion_test;
#[path = "bits_operator_test.rs"]
mod bits_operator_test;
#[path = "bits_same_width_conversion_test.rs"]
mod bits_same_width_conversion_test;
#[path = "bits_widening_test.rs"]
mod bits_widening_test;
#[path = "bottom_join_test.rs"]
mod bottom_join_test;
#[path = "bottom_operand_test.rs"]
mod bottom_operand_test;
#[path = "bounded_capacity_slot_test.rs"]
mod bounded_capacity_slot_test;
#[path = "bounded_identity_test.rs"]
mod bounded_identity_test;
#[path = "bounded_list_test.rs"]
mod bounded_list_test;
#[path = "bounded_string_conversion_test.rs"]
mod bounded_string_conversion_test;
#[path = "bounded_text_argument_test.rs"]
mod bounded_text_argument_test;
#[path = "builtin_unknown_method_test.rs"]
mod builtin_unknown_method_test;
#[path = "bytes_endian_conversion_test.rs"]
mod bytes_endian_conversion_test;
#[path = "bytes_list_conversion_test.rs"]
mod bytes_list_conversion_test;
#[path = "bytes_tensor_bytes_list_test.rs"]
mod bytes_tensor_bytes_list_test;
#[path = "bytes_tensor_conversion_test.rs"]
mod bytes_tensor_conversion_test;
#[path = "call_default_test.rs"]
mod call_default_test;
#[path = "call_test.rs"]
mod call_test;
#[path = "caught_union_test.rs"]
pub(crate) mod caught_union_test;
#[path = "cfa_join_test.rs"]
mod cfa_join_test;
#[path = "chained_intrinsic_receiver_test.rs"]
mod chained_intrinsic_receiver_test;
#[path = "channel_view_locale_test.rs"]
mod channel_view_locale_test;
#[path = "checked_access_fault_channel_test.rs"]
mod checked_access_fault_channel_test;
#[path = "checked_store_failable_test.rs"]
mod checked_store_failable_test;
#[path = "class_optional_into_plain_test.rs"]
mod class_optional_into_plain_test;
#[path = "closing_resource_target_refusal_test.rs"]
mod closing_resource_target_refusal_test;
#[path = "closing_test.rs"]
mod closing_test;
#[path = "closure_qualifier_widen_test.rs"]
mod closure_qualifier_widen_test;
#[path = "coalesce_plain_test.rs"]
mod coalesce_plain_test;
#[path = "coalesce_tensor_read_test.rs"]
mod coalesce_tensor_read_test;
#[path = "collection_closure_test.rs"]
mod collection_closure_test;
#[path = "const_share_into_var_test.rs"]
mod const_share_into_var_test;
#[path = "construction_source_test.rs"]
mod construction_source_test;
#[path = "contract_bound_test.rs"]
mod contract_bound_test;
#[path = "control_destinations_test.rs"]
mod control_destinations_test;
#[path = "conversion_extra_width_argument_test.rs"]
mod conversion_extra_width_argument_test;
#[path = "conversion_function_route_test.rs"]
mod conversion_function_route_test;
#[path = "convert_test.rs"]
mod convert_test;
#[path = "copy_marked_operand_test.rs"]
mod copy_marked_operand_test;
#[path = "dead_call_default_test.rs"]
mod dead_call_default_test;
#[path = "decimal_abs_store_test.rs"]
mod decimal_abs_store_test;
#[path = "decimal_constant_join_test.rs"]
mod decimal_constant_join_test;
#[path = "decimal_conversion_test.rs"]
mod decimal_conversion_test;
#[path = "decimal_width_literal_test.rs"]
mod decimal_width_literal_test;
#[path = "diverging_guard_narrowing_test.rs"]
mod diverging_guard_narrowing_test;
#[path = "duplicability_test.rs"]
mod duplicability_test;
#[path = "element_relaxation_test.rs"]
mod element_relaxation_test;
#[path = "empty_dense_test.rs"]
mod empty_dense_test;
#[path = "enum_access_honesty_test.rs"]
mod enum_access_honesty_test;
#[path = "enum_order_test.rs"]
mod enum_order_test;
#[path = "equality_exact_types_test.rs"]
mod equality_exact_types_test;
#[path = "est_finite_test.rs"]
mod est_finite_test;
#[path = "est_type_target_test.rs"]
mod est_type_target_test;
#[path = "explicit_size_marker_test.rs"]
mod explicit_size_marker_test;
#[path = "expr_exit_test.rs"]
mod expr_exit_test;
#[path = "failable_conversion_handler_test.rs"]
mod failable_conversion_handler_test;
#[path = "failable_float_round_test.rs"]
mod failable_float_round_test;
#[path = "failable_intrinsic_typed_error_test.rs"]
mod failable_intrinsic_typed_error_test;
#[path = "failable_scalar_arith_test.rs"]
mod failable_scalar_arith_test;
#[path = "family_pattern_test.rs"]
mod family_pattern_test;
#[path = "field_modifier_write_test.rs"]
mod field_modifier_write_test;
#[path = "field_walk_specialize_test.rs"]
mod field_walk_specialize_test;
#[path = "fieldless_type_access_test.rs"]
mod fieldless_type_access_test;
#[path = "float_constant_conversion_bounds_test.rs"]
mod float_constant_conversion_bounds_test;
#[path = "float_family_crossing_test.rs"]
mod float_family_crossing_test;
#[path = "float_literal_receiver_test.rs"]
mod float_literal_receiver_test;
#[path = "float_param_test.rs"]
mod float_param_test;
#[path = "flow_range_access_test.rs"]
mod flow_range_access_test;
#[path = "flow_range_ceiling_test.rs"]
mod flow_range_ceiling_test;
#[path = "flow_range_count_methods_test.rs"]
mod flow_range_count_methods_test;
#[path = "flow_range_index_test.rs"]
mod flow_range_index_test;
#[path = "flow_range_len_offset_test.rs"]
mod flow_range_len_offset_test;
#[path = "flow_range_mut_when_test.rs"]
mod flow_range_mut_when_test;
#[path = "flow_range_produce_test.rs"]
mod flow_range_produce_test;
#[path = "flow_range_test.rs"]
mod flow_range_test;
#[path = "flow_range_warn_test.rs"]
mod flow_range_warn_test;
#[path = "for_indexed_test.rs"]
mod for_indexed_test;
#[path = "format_test.rs"]
mod format_test;
#[path = "g1_repair_test.rs"]
mod g1_repair_test;
#[path = "gate_law_totality_test.rs"]
mod gate_law_totality_test;
#[path = "generator_cursor_test.rs"]
mod generator_cursor_test;
#[path = "generic_call_test.rs"]
mod generic_call_test;
#[path = "generic_defaults_test.rs"]
mod generic_defaults_test;
#[path = "generic_float_admission_test.rs"]
mod generic_float_admission_test;
#[path = "generic_params_test.rs"]
mod generic_params_test;
#[path = "generic_policy_test.rs"]
mod generic_policy_test;
#[path = "generic_policy_via_marker_test.rs"]
mod generic_policy_via_marker_test;
#[path = "generic_value_callee_test.rs"]
mod generic_value_callee_test;
#[path = "glyph_binary_test.rs"]
mod glyph_binary_test;
#[path = "glyph_same_shape_test.rs"]
mod glyph_same_shape_test;
#[path = "gradient_test.rs"]
mod gradient_test;
#[path = "group_prefix_test.rs"]
mod group_prefix_test;
#[path = "hashable_key_test.rs"]
mod hashable_key_test;
#[path = "imported_axis_marker_test.rs"]
mod imported_axis_marker_test;
#[path = "imported_float_store_test.rs"]
mod imported_float_store_test;
#[path = "imported_generic_enum_test.rs"]
mod imported_generic_enum_test;
#[path = "inclusion_glyph_test.rs"]
mod inclusion_glyph_test;
#[path = "index_containment_test.rs"]
mod index_containment_test;
#[path = "inf_typing_test.rs"]
mod inf_typing_test;
#[path = "inf_widen_test.rs"]
mod inf_widen_test;
#[path = "infinity_literal_test.rs"]
mod infinity_literal_test;
#[path = "integer_range_test.rs"]
mod integer_range_test;
#[path = "interval_step_test.rs"]
mod interval_step_test;
#[path = "for_fields_test.rs"]
mod itera_campi_test;
#[path = "for_element_test.rs"]
mod itera_element_test;
#[path = "k10_tensor_shape_law_test.rs"]
mod k10_tensor_shape_law_test;
#[path = "kernel_arithmetic_widen_test.rs"]
mod kernel_arithmetic_widen_test;
#[path = "kernel_index_warning_test.rs"]
mod kernel_index_warning_test;
#[path = "kernel_int_literal_test.rs"]
mod kernel_int_literal_test;
#[path = "kernel_vector_slice_test.rs"]
mod kernel_vector_slice_test;
#[path = "keyed_literal_test.rs"]
mod keyed_literal_test;
#[path = "list_element_witness_test.rs"]
mod list_element_witness_test;
#[path = "list_operator_test.rs"]
mod list_operator_test;
#[path = "list_selection_test.rs"]
mod list_selection_test;
#[path = "logsumexp_test.rs"]
mod logsumexp_test;
#[path = "loop_shape_test.rs"]
mod loop_shape_test;
#[path = "map_fields_test.rs"]
mod map_fields_test;
#[path = "marker_hole_test.rs"]
mod marker_hole_test;
#[path = "match_closed_set_test.rs"]
mod match_closed_set_test;
#[path = "matrix_intrinsic_test.rs"]
mod matrix_intrinsic_test;
#[path = "matrix_lift_test.rs"]
mod matrix_lift_test;
#[path = "member_privacy_test.rs"]
mod member_privacy_test;
#[path = "membership_member_widen_test.rs"]
mod membership_member_widen_test;
#[path = "mutating_intrinsic_test.rs"]
mod mutating_intrinsic_test;
#[path = "namespace_shadow_test.rs"]
mod namespace_shadow_test;
#[path = "narrowing_control_flow_test.rs"]
mod narrowing_control_flow_test;
#[path = "narrowing_mut_field_test.rs"]
mod narrowing_mut_field_test;
#[path = "never_channel_test.rs"]
mod never_channel_test;
#[path = "non_null_mutating_receiver_test.rs"]
mod non_null_mutating_receiver_test;
#[path = "numeric_value_equality_test.rs"]
mod numeric_value_equality_test;
#[path = "optional_chain_call_test.rs"]
mod optional_chain_call_test;
#[path = "optional_element_get_test.rs"]
mod optional_element_get_test;
#[path = "optional_into_plain_test.rs"]
mod optional_into_plain_test;
#[path = "optional_list_literal_test.rs"]
mod optional_list_literal_test;
#[path = "ordering_test.rs"]
mod ordering_test;
#[path = "enum_conversion_test.rs"]
mod ordo_conversion_test;
#[path = "persistent_field_guard_test.rs"]
mod persistent_field_guard_test;
#[path = "pin_store_test.rs"]
mod pin_store_test;
#[path = "policy_slot_visibility_test.rs"]
mod policy_slot_visibility_test;
#[path = "potentia_exponent_test.rs"]
mod potentia_exponent_test;
#[path = "predicate_twins_test.rs"]
mod predicate_twins_test;
#[path = "queue_stack_test.rs"]
mod queue_stack_test;
#[path = "rational_test.rs"]
mod rational_test;
#[path = "rational_text_test.rs"]
mod rational_text_test;
#[path = "reduction_test.rs"]
mod reduction_test;
#[path = "regex_conversion_failable_test.rs"]
mod regex_conversion_failable_test;
#[path = "register_conversion_test.rs"]
mod register_conversion_test;
#[path = "register_math_test.rs"]
mod register_math_test;
#[path = "relations_test.rs"]
mod relations_test;
#[path = "rounding_conversion_test.rs"]
mod rounding_conversion_test;
#[path = "scalar_extrema_join_test.rs"]
mod scalar_extrema_join_test;
#[path = "scalar_math_test.rs"]
mod scalar_math_test;
#[path = "scalar_order_test.rs"]
mod scalar_order_test;
#[path = "scalar_unknown_method_test.rs"]
mod scalar_unknown_method_test;
#[path = "scan_test.rs"]
mod scan_test;
#[path = "channel_route_typing_test.rs"]
mod sermo_route_typing_test;
#[path = "shape_length_range_test.rs"]
mod shape_length_range_test;
#[path = "shape_obligations_test.rs"]
mod shape_obligations_test;
#[path = "sincos_scope_test.rs"]
mod sincos_scope_test;
#[path = "sink_method_test.rs"]
mod sink_method_test;
#[path = "sinking_test.rs"]
mod sinking_test;
#[path = "slot_lift_test.rs"]
mod slot_lift_test;
#[path = "sort_expr_test.rs"]
mod sort_expr_test;
#[path = "sort_key_test.rs"]
mod sort_key_test;
#[path = "space_axis_type_test.rs"]
mod space_axis_type_test;
#[path = "space_binder_test.rs"]
mod space_binder_test;
#[path = "space_coordinate_range_test.rs"]
mod space_coordinate_range_test;
#[path = "space_decode_test.rs"]
mod space_decode_test;
#[path = "space_dependent_test.rs"]
mod space_dependent_test;
#[path = "space_domain_metrics_test.rs"]
mod space_domain_metrics_test;
#[path = "space_family_test.rs"]
mod space_family_test;
#[path = "space_method_test.rs"]
mod space_method_test;
#[path = "space_point_test.rs"]
mod space_point_test;
#[path = "space_predicate_test.rs"]
mod space_predicate_test;
#[path = "store_policy_test.rs"]
mod store_policy_test;
#[path = "store_position_test.rs"]
mod store_position_test;
#[path = "store_ruling51_part3_test.rs"]
mod store_ruling51_part3_test;
#[path = "target_import_condition_test.rs"]
mod target_import_condition_test;
#[path = "target_import_ordering_test.rs"]
mod target_import_ordering_test;
#[path = "target_import_store_test.rs"]
mod target_import_store_test;
#[path = "target_import_structural_test.rs"]
mod target_import_structural_test;
#[path = "target_import_test.rs"]
mod target_import_test;
#[path = "tensor_edge_policy_call_test.rs"]
mod tensor_edge_policy_call_test;
#[path = "tensor_edge_policy_generic_test.rs"]
mod tensor_edge_policy_generic_test;
#[path = "tensor_edge_policy_type_test.rs"]
mod tensor_edge_policy_type_test;
#[path = "tensor_index_test.rs"]
mod tensor_index_test;
#[path = "tensor_index_width_test.rs"]
mod tensor_index_width_test;
#[path = "tensor_lattice_matrix_test.rs"]
mod tensor_lattice_matrix_test;
#[path = "tensor_lift_test.rs"]
mod tensor_lift_test;
#[path = "tensor_math2_test.rs"]
mod tensor_math2_test;
#[path = "tensor_math_test.rs"]
mod tensor_math_test;
#[path = "tensor_permute_locale_test.rs"]
mod tensor_permute_locale_test;
#[path = "tensor_type_directed_test.rs"]
mod tensor_type_directed_test;
#[path = "text_cursor_test.rs"]
mod text_cursor_test;
#[path = "text_get_test.rs"]
mod text_get_test;
#[path = "trap_test.rs"]
mod trap_test;
#[path = "true_division_test.rs"]
mod true_division_test;
#[path = "tuple_key_index_test.rs"]
mod tuple_key_index_test;
#[path = "type_argument_invariance_test.rs"]
mod type_argument_invariance_test;
#[path = "type_hole_union_infer_test.rs"]
mod type_hole_union_infer_test;
#[path = "type_hole_union_join_test.rs"]
mod type_hole_union_join_test;
#[path = "type_hole_union_warnings_test.rs"]
mod type_hole_union_warnings_test;
#[path = "type_pattern_test.rs"]
mod type_pattern_test;
#[path = "type_word_value_name_test.rs"]
mod type_word_value_name_test;
#[path = "unimplemented_function_test.rs"]
mod unimplemented_function_test;
#[path = "union_construction_test.rs"]
mod union_construction_test;
#[path = "union_conversion_test.rs"]
mod union_conversion_test;
#[path = "union_member_refinement_test.rs"]
mod union_member_refinement_test;
#[path = "union_overlap_access_test.rs"]
mod union_overlap_access_test;
#[path = "union_pattern_test.rs"]
mod union_pattern_test;
#[path = "union_shared_test.rs"]
mod union_shared_test;
#[path = "union_value_test.rs"]
mod union_value_test;
#[path = "value_map_key_test.rs"]
mod value_map_key_test;
#[path = "vector_lift_test.rs"]
mod vector_lift_test;
#[path = "via_param_test.rs"]
mod via_param_test;
#[path = "width_constant_test.rs"]
mod width_constant_test;
#[path = "word_route_test.rs"]
mod word_route_test;
#[path = "z3_annotation_extent_test.rs"]
mod z3_annotation_extent_test;
#[path = "z3_anonymous_param_test.rs"]
mod z3_anonymous_param_test;
#[path = "z3_signature_lift_test.rs"]
mod z3_signature_lift_test;

#[path = "."]
mod passes_typecheck_ops_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::ops::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "ops_test.rs"]
    mod ops_test;
}

#[path = "."]
mod passes_typecheck_reduction_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::reduction::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
    #[path = "carried_reduce_corpus_test.rs"]
    mod carried_reduce_corpus_tests;
    #[path = "reduction_implied_range_test.rs"]
    mod implied_range_tests;
    #[path = "reduction_discipline_test.rs"]
    mod reduction_discipline_tests;
    #[path = "reduction_prelude_test.rs"]
    mod reduction_prelude_tests;
}

#[path = "."]
mod passes_typecheck_space_tests {
    #[allow(unused_imports)]
    use super::test_support;
    #[allow(unused_imports)]
    use crate::passes::typecheck::space::*;
    #[allow(unused_imports)]
    use crate::passes::typecheck::{flow_range_probe, *};
    #[allow(unused_imports)]
    use crate::*;
    #[allow(unused_imports)]
    use crate::{
        DefId, FuncSig, InferVar, NumericWidth, ParamType, Primitive, Resolver, SemanticErrorKind,
        SemanticParamMode, Type, TypeId, TypeTable,
    };
    #[allow(unused_imports)]
    use handroll::{FxHashMap, FxHashSet};
    #[allow(unused_imports)]
    use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
    #[allow(unused_imports)]
    use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
    #[allow(unused_imports)]
    use radix_hir::*;
    #[allow(unused_imports)]
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    #[allow(unused_imports)]
    use radix_lexer::{Interner, Span, Symbol};
    #[allow(unused_imports)]
    use radix_target::Target;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};
}
