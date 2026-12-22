//! Typing, shape inference, bounds checking, and diagnostics for Tensor `.topk<size K[, via asc|desc]>([axis k])`.
//!
//! Enforces the settled prior work / prior work contract:
//! - Generic order `<size K>` first, optional `via asc | desc` second (word-only, default `desc`).
//! - Omitted axis admits rank-one receivers only (axis 0); higher rank requires one `axis`-marked
//!   compile-time integer in `0 <= axis < rank`.
//! - Ordered real numeric element types only.
//! - Compile-time `0 <= K <= selected_extent`; `K = 0` succeeds even for symbolic selected extents;
//!   positive `K` requires a static selected extent with `N - 1 <= u32::MAX`.
//! - Preserves unselected dimensions (including symbolic ones) and returns
//!   `[Tensor<T, out_shape>, Tensor<u32, out_shape>]`.

use radix_diagnostics::DiagnosticId;
use radix_hir::HirCallArg;
use radix_lexer::Span;
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

use super::TypeChecker;
use super::flow_range::{BoundKey, axis_bound};

fn is_ordered_real_numeric_element(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float) => return true,
            Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8
                | NumericWidth::I16
                | NumericWidth::I32
                | NumericWidth::I64
                | NumericWidth::U8
                | NumericWidth::U16
                | NumericWidth::U32
                | NumericWidth::U64,
            ) => return true,
            Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64,
            ) => return true,
            _ => return false,
        }
    }
}

fn canonical_direction_word<'a>(
    word: &'a str,
    locale_pack: Option<&'a crate::locale::LocalePack>,
) -> Option<&'a str> {
    match locale_pack {
        Some(pack) => pack.keyword_latin_key(word),
        None => Some(word),
    }
}

fn resolve_const_size_name(checker: &TypeChecker<'_>, name: &str) -> Option<i128> {
    let sym = checker.interner?.lookup(name)?;
    if let Some(def_id) = checker.hir_value_binding_def(sym)
        && let Some(&value) = checker.const_values.const_int_values.get(&def_id)
    {
        return Some(value);
    }
    if let Some(def_id) = checker.resolver.lookup(sym)
        && let Some(&value) = checker.const_values.const_int_values.get(&def_id)
    {
        return Some(value);
    }
    None
}

fn concrete_extent(checker: &mut TypeChecker<'_>, dim: IndexId) -> Option<u64> {
    let dim = checker.resolve_index(dim);
    if let IndexExpr::Literal(value) = checker.types.get_index(dim) {
        return Some(*value);
    }
    match axis_bound(checker.types, &mut checker.index_infer, dim)? {
        BoundKey::Const(value) => u64::try_from(value).ok(),
        _ => None,
    }
}

fn validate_direction_policy(checker: &mut TypeChecker<'_>, ty: TypeId, span: Span) -> bool {
    let Some(interner) = checker.interner else {
        return false;
    };
    let Type::Param(symbol) = checker.types.get(ty) else {
        checker.invalid_operand_types(DiagnosticId::OrdinaPolicyInvalid, span);
        return false;
    };
    let spelling = interner.resolve(*symbol);
    let Some(word) = radix_types::parse_explicit_policy(spelling) else {
        if radix_types::parse_explicit_size(spelling).is_some() {
            checker.invalid_operand_types(DiagnosticId::TensorTopkGenericArity, span);
        } else {
            checker.invalid_operand_types(DiagnosticId::OrdinaPolicyInvalid, span);
        }
        return false;
    };
    if word == "_" {
        checker.invalid_operand_types(DiagnosticId::PolicyHoleUnsolved, span);
        return false;
    }
    if let Some(operand) = interner.lookup(word)
        && checker.is_policy_param_symbol(operand)
    {
        let mut canonical_map: Vec<(String, radix_lexer::KeywordId)> = Vec::new();
        let subset = checker
            .fn_scope
            .generics
            .policy_domains
            .get(&operand)
            .is_some_and(|domain| {
                !domain.members.is_empty()
                    && domain.members.iter().all(|member| {
                        let member_word = interner.resolve(*member);
                        canonical_direction_word(member_word, checker.config.locale_pack)
                            .and_then(radix_lexer::KeywordId::from_canonical_key)
                            .filter(|kw| {
                                matches!(
                                    kw,
                                    radix_lexer::KeywordId::Ascendens
                                        | radix_lexer::KeywordId::Descendens
                                )
                            })
                            .is_some_and(|keyword| {
                                canonical_map.push((member_word.to_owned(), keyword));
                                true
                            })
                    })
            });
        if !subset {
            checker.invalid_operand_types_with_args(
                DiagnosticId::PolicyDomainNotSubset,
                span,
                &[("policy", word.to_owned())],
            );
            return false;
        }
        if !canonical_map.is_empty()
            && let Some(call_id) = checker.shape_site.call
        {
            checker
                .types
                .forwarded_builtin_policy_words
                .insert(call_id.0, canonical_map);
        }
        return true;
    }
    let Some(canonical_kw) = canonical_direction_word(word, checker.config.locale_pack)
        .and_then(radix_lexer::KeywordId::from_canonical_key)
        .filter(|kw| {
            matches!(
                kw,
                radix_lexer::KeywordId::Ascendens | radix_lexer::KeywordId::Descendens
            )
        })
    else {
        checker.invalid_operand_types(DiagnosticId::OrdinaPolicyInvalid, span);
        return false;
    };
    if let Some(canonical_sym) = interner.lookup(canonical_kw.canonical_key())
        && let Some(dir_sym) = interner.lookup("direction")
    {
        checker
            .types
            .resolved_generic_calls
            .push(radix_types::ResolvedGenericCall {
                call_span: span,
                call_id: checker.shape_site.call,
                callee: None,
                bindings: vec![radix_types::ResolvedGenericBinding {
                    name: dir_sym,
                    source: radix_types::GenericBindingSource::Explicit,
                    witness: radix_types::GenericWitness::Policy(
                        radix_types::GenericPolicyArg::Policy(canonical_sym),
                    ),
                }],
            });
    }
    true
}

/// Typecheck `x.topk<size K[, via asc | desc]>([axis k])` on a Tensor receiver.
pub(super) fn check_tensor_topk(
    checker: &mut TypeChecker<'_>,
    payload_ty: TypeId,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: Span,
    argsort: bool,
) -> TypeId {
    // 1. Validate value arity and generic presence/order/arity.
    if args.len() > 1 {
        checker.invalid_operand_types(DiagnosticId::TensorTopkValueArity, span);
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }

    if !argsort && explicit_type_args.is_empty() {
        checker.invalid_operand_types(DiagnosticId::TensorTopkSizeRequired, span);
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }

    if !argsort && let Some(interner) = checker.interner {
        let mut saw_size = false;
        for (index, &ty) in explicit_type_args.iter().enumerate() {
            let Type::Param(sym) = checker.types.get(ty) else {
                continue;
            };
            let spelling = interner.resolve(*sym);
            if radix_types::parse_explicit_size(spelling).is_some() {
                saw_size = true;
                continue;
            }
            if radix_types::parse_explicit_policy(spelling).is_some() && !saw_size {
                let has_later_size = explicit_type_args[index + 1..].iter().any(|candidate| {
                    matches!(
                        checker.types.get(*candidate),
                        Type::Param(sym)
                            if radix_types::parse_explicit_size(interner.resolve(*sym)).is_some()
                    )
                });
                let diag = if has_later_size {
                    DiagnosticId::TensorTopkGenericOrder
                } else {
                    DiagnosticId::TensorTopkSizeRequired
                };
                checker.invalid_operand_types(diag, span);
                checker.typecheck_call_arg_exprs(args);
                return checker.error_type;
            }
        }
    }

    if explicit_type_args.len() > if argsort { 1 } else { 2 } {
        checker.invalid_operand_types(DiagnosticId::TensorTopkGenericArity, span);
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }

    // 2. Resolve scalar compile-time `size K`.
    let k_size = match explicit_type_args.first().map(|id| checker.types.get(*id)) {
        Some(Type::Param(sym)) => checker
            .interner
            .and_then(|interner| radix_types::parse_explicit_size(interner.resolve(*sym))),
        _ => None,
    };
    let k: u64 = if argsort {
        0
    } else {
        match k_size {
            Some(radix_types::ExplicitSize::Natural(value)) => value,
            Some(radix_types::ExplicitSize::Name(name)) => {
                let Some(val) = resolve_const_size_name(checker, name) else {
                    checker.invalid_operand_types(DiagnosticId::TensorTopkSizeInvalid, span);
                    checker.typecheck_call_arg_exprs(args);
                    return checker.error_type;
                };
                let Ok(k_u64) = u64::try_from(val) else {
                    checker.invalid_operand_types(DiagnosticId::TensorTopkSizeInvalid, span);
                    checker.typecheck_call_arg_exprs(args);
                    return checker.error_type;
                };
                k_u64
            }
            Some(radix_types::ExplicitSize::Shape(_)) | None => {
                checker.invalid_operand_types(DiagnosticId::TensorTopkSizeInvalid, span);
                checker.typecheck_call_arg_exprs(args);
                return checker.error_type;
            }
        }
    };

    // 3. Validate optional direction policy (`via asc | desc`).
    if let Some(&direction) = explicit_type_args.get(if argsort { 0 } else { 1 })
        && !validate_direction_policy(checker, direction, span)
    {
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }

    // 4. Inspect receiver tensor element type and logical dimensions.
    let resolved_recv = checker.resolve_inferred_type(payload_ty);
    let (elem, shape) = match checker.types.get(resolved_recv) {
        Type::Tensor(elem, shape) => (*elem, *shape),
        _ => {
            checker.typecheck_call_arg_exprs(args);
            return checker.error_type;
        }
    };
    let elem = checker.resolve_inferred_type(elem);
    if !is_ordered_real_numeric_element(checker.types, elem) {
        checker.invalid_operand_types(DiagnosticId::TensorTopkElementUnsupported, span);
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }

    let shape = checker.resolve_index(shape);
    let mut dims = match checker.types.get_index(shape).clone() {
        IndexExpr::Tuple(dims) if !dims.is_empty() => dims,
        IndexExpr::Literal(_) => vec![shape],
        _ => {
            checker.invalid_operand_types(DiagnosticId::TensorTopkExtentNotStatic, span);
            checker.typecheck_call_arg_exprs(args);
            return checker.error_type;
        }
    };

    // 5. Resolve axis: omitted axis is axis 0 on rank-one only; higher rank requires `axis k`.
    let axis: usize = if args.is_empty() {
        if dims.len() == 1 {
            0
        } else {
            checker.invalid_operand_types(DiagnosticId::TensorTopkAxisRequired, span);
            return checker.error_type;
        }
    } else {
        let arg = &mut args[0];
        let had_marker = arg.marker == Some(radix_hir::HirArgMarker::Axis);
        checker.check_axis_marker(arg, true);
        checker.check_expr(&mut arg.expr);
        if !had_marker {
            return checker.error_type;
        }
        let Some(axis_val) = super::integer_range::const_int_value_resolved(
            &arg.expr,
            &checker.const_values.const_int_values,
        ) else {
            checker.invalid_operand_types(DiagnosticId::IndexedAxisNotConstant, arg.span);
            return checker.error_type;
        };
        let Ok(axis_idx) = usize::try_from(axis_val) else {
            checker.invalid_operand_types(DiagnosticId::AxisReductionOutOfRange, arg.span);
            return checker.error_type;
        };
        if axis_idx >= dims.len() {
            checker.invalid_operand_types(DiagnosticId::AxisReductionOutOfRange, arg.span);
            return checker.error_type;
        }
        axis_idx
    };

    // 6. Prove K bounds and u32 index range; argsort uses the full selected extent.
    let selected_dim = dims[axis];
    let static_extent = concrete_extent(checker, selected_dim);
    if argsort {
        if let Some(extent) = static_extent
            && extent > 0
            && extent - 1 > u64::from(u32::MAX)
        {
            checker.invalid_operand_types_with_args(
                DiagnosticId::TensorTopkIndexOverflow,
                span,
                &[("extent", extent.to_string())],
            );
            return checker.error_type;
        }
    } else if k > 0 {
        let Some(extent) = static_extent else {
            checker.invalid_operand_types(DiagnosticId::TensorTopkExtentNotStatic, span);
            return checker.error_type;
        };
        if k > extent {
            checker.invalid_operand_types_with_args(
                DiagnosticId::TensorTopkCountExceedsExtent,
                span,
                &[("k", k.to_string()), ("extent", extent.to_string())],
            );
            return checker.error_type;
        }
        if extent - 1 > u64::from(u32::MAX) {
            checker.invalid_operand_types_with_args(
                DiagnosticId::TensorTopkIndexOverflow,
                span,
                &[("extent", extent.to_string())],
            );
            return checker.error_type;
        }
    }

    // 7. Build `[Tensor<T, out_shape>, Tensor<u32, out_shape>]`, preserving unselected dimensions.
    let out_shape = if argsort {
        shape
    } else {
        dims[axis] = checker.types.intern_index(IndexExpr::Literal(k));
        checker.types.intern_index(IndexExpr::Tuple(dims))
    };
    let values_ty = checker.types.tensor_with_shape(elem, out_shape);
    let u32_ty = checker
        .types
        .sized_numeric(Primitive::Int, NumericWidth::U32);
    let indices_ty = checker.types.tensor_with_shape(u32_ty, out_shape);
    let pair = checker
        .types
        .intern(Type::Tuple(vec![values_ty, indices_ty]));
    if argsort { indices_ty } else { pair }
}

#[cfg(test)]
#[path = "intrinsics_tensor_topk_test.rs"]
mod tests;
