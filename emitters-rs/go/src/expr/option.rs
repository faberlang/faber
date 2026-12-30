//! Optional-value lowering for Go expressions.
//!
//! Faber optionals lower to Go pointers. This file owns the pointer contract at
//! expression boundaries: wrapping non-optional values, preserving expressions
//! that already produce native option pointers, coalescing through nil checks,
//! and lowering optional/non-null chains for fields, indexes, and calls.
//!
//! INVARIANTS
//! ==========
//! - `nil` is the empty optional value.
//! - Non-optional expressions assigned to an optional target are wrapped by
//!   taking the address of a local temporary.
//! - Optional chains return `nil` on absent values, failed dynamic map checks,
//!   missing map keys, or out-of-range indexes.
//! - Non-null chains are assertions by omission: this backend emits direct Go
//!   access and lets Go panic if the value is invalid.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Whether `ty` is a genus (Go `*T`, already nilable), directly or through an
/// option or reference: an optional genus needs no pointer layer of its own.
pub(super) fn is_genus_type(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    types::is_genus_pointer(codegen, ty)
}

/// Whether `ty` is already carried as a nilable Go pointer (`*Genus` or `*T`
/// for an option), so wrapping it in another optional layer keeps a single
/// pointer carrier.
pub(super) fn is_pointer_option_carrier(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    is_genus_type(codegen, ty)
        || matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Option(_)
        )
}

/// How a `T ∪ none` read of a stored element of type `elem_ty` is returned: an
/// element that is already pointer-shaped (a genus, or an option) is the
/// optional itself, so the wrapper returns `v`; any other element is boxed
/// (`func() *T`, `return &v`).
pub(super) fn optional_read_shape(
    codegen: &GoCodegen<'_>,
    elem_ty: radix_types::TypeId,
) -> (&'static str, &'static str) {
    let pointer_shaped = is_genus_type(codegen, elem_ty)
        || matches!(
            normalize_receiver_type(codegen.types.get(elem_ty), codegen.types),
            Type::Option(_)
        );
    if pointer_shaped {
        ("func() ", "return v")
    } else {
        ("func() *", "return &v")
    }
}

pub(super) fn expr_is_native_option_value(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    // An `optional` parameter is `*T` storage under its payload type: it
    // already is the native optional, absent or not.
    if matches!(&expr.kind, HirExpressionKind::Path(def)
        if codegen.binding_stores_option(*def) && !codegen.is_deref_path(*def))
    {
        return true;
    }
    // An imported module constant folds to a literal at emission (the
    // single-file emit has no provider namespace to qualify it with), so it is
    // a plain value even when its namespace member read is Option-typed.
    if let HirExpressionKind::Field(object, field) = &expr.kind
        && let HirExpressionKind::Path(module) = &object.kind
        && codegen.imported_constant(*module, *field).is_some()
    {
        return false;
    }
    // A carried fold emits its resolved state carrier, which may already be
    // optional even when contextual typing adjusts the expression's type.
    if let HirExpressionKind::CarriedReduce {
        state_ty: Some(ty), ..
    } = &expr.kind
    {
        return matches!(
            normalize_receiver_type(codegen.types.get(*ty), codegen.types),
            Type::Option(_)
        );
    }
    // Contextual typing may give a plain field read the destination's option
    // type; its Go storage still follows the declared field type.
    if let HirExpressionKind::Field(object, field) = &expr.kind
        && let Some(ty) = object.ty
        && let Type::Struct(def) = normalize_receiver_type(codegen.types.get(ty), codegen.types)
        && let Some(field_ty) = codegen.struct_field_type(*def, *field)
    {
        return codegen.struct_field_is_sponte(*def, *field)
            || matches!(
                normalize_receiver_type(codegen.types.get(field_ty), codegen.types),
                Type::Option(_)
            );
    }
    // These expression forms already emit a pointer-shaped optional when their
    // semantic type is `Option`; wrapping them again would create **T.
    if !matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Option(_))
    ) {
        return false;
    }

    // An explicit `↦` into a plain type that lands in an optional slot
    // produces the plain value: the slot wraps it.
    if let HirExpressionKind::Conversion {
        target: radix_hir::HirConversionTarget::Type(target),
        ..
    } = &expr.kind
        && !matches!(
            normalize_receiver_type(codegen.types.get(*target), codegen.types),
            Type::Option(_)
        )
    {
        return false;
    }

    matches!(
        expr.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(_, _)
            | HirExpressionKind::Index(_, _)
            | HirExpressionKind::OptionalChain(_, _)
            | HirExpressionKind::NonNull(_, _)
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Conversion { .. }
            | HirExpressionKind::If { .. }
            | HirExpressionKind::Block(_)
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Reduction { .. }
            | HirExpressionKind::ReadLine
            | HirExpressionKind::CallDefault { .. }
    ) || (matches!(
        expr.kind,
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
    ) && call_emits_optional_pointer(codegen, expr))
}

/// Whether a call's Go emission is already the pointer-shaped optional. A call
/// whose static type is optional only carries the pointer when its callee
/// declares an optional result; a call to a plain-result function can be typed
/// optional by its destination slot, and that slot must wrap the plain value.
/// A generic callee declares a type parameter, so its result is read through
/// the call's recorded instantiation: the destination alone cannot say which
/// carrier Go infers.
fn call_emits_optional_pointer(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let (callee_def, declared) = match &expr.kind {
        HirExpressionKind::Call(callee, _, _, _) => {
            let def = match &callee.kind {
                HirExpressionKind::Path(def_id) => Some(*def_id),
                _ => None,
            };
            let declared = def
                .and_then(|def_id| codegen.function_ret_ty(def_id))
                .or_else(|| super::call::callee_func_sig(codegen, callee).map(|sig| sig.ret));
            (def, declared)
        }
        HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
            let def = receiver.ty.and_then(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::Struct(def_id) | Type::Interface(def_id) => {
                        codegen.genus_method_def_id(*def_id, *method)
                    }
                    _ => None,
                }
            });
            (def, def.and_then(|def| codegen.function_ret_ty(def)))
        }
        _ => (None, None),
    };
    let Some(result) = declared else {
        // An unresolvable callee keeps the existing native-pointer reading.
        return true;
    };
    match normalize_receiver_type(codegen.types.get(result), codegen.types) {
        Type::Option(_) => true,
        // The generic callee's declared result is its type parameter; Go infers
        // the carrier from the argument, so read the instantiation the checker
        // recorded for this call instead of the hit-or-miss destination type.
        Type::Param(name) => generic_result_is_option(codegen, callee_def, expr.id, *name),
        _ => false,
    }
}

/// Whether the type parameter `name` of the generic call `call_id` is bound to
/// an optional type at this call site. The checker records one resolved binding
/// per declared parameter, so no inference is repeated here.
fn generic_result_is_option(
    codegen: &GoCodegen<'_>,
    callee: Option<radix_types::DefId>,
    call_id: radix_hir::HirId,
    name: radix_lexer::Symbol,
) -> bool {
    let Some(call) = radix_types::find_resolved_generic_call(
        &codegen.types.resolved_generic_calls,
        callee,
        call_id,
    ) else {
        return false;
    };
    call.bindings
        .iter()
        .find(|binding| binding.name == name)
        .is_some_and(|binding| match binding.witness {
            radix_types::GenericWitness::Type(ty) => matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Option(_)
            ),
            _ => false,
        })
}

/// A source-written numeric literal (possibly negated), whose Go spelling is
/// an untyped constant that `:=` would default to `int` or `float64`.
fn written_numeric_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            radix_hir::HirLiteral::Int(_)
            | radix_hir::HirLiteral::Float(_)
            | radix_hir::HirLiteral::FloatText { .. },
        ) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
            written_numeric_literal(operand)
        }
        _ => false,
    }
}

pub(super) fn generate_coalesce_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // `a ?? b` is a nil check against the pointer representation. If the whole
    // expression still returns an option, keep the pointer; otherwise deref the
    // present value before falling through to the fallback.
    match lhs
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Tensor(element, _)) => {
            if let Type::Option(inner) =
                normalize_receiver_type(codegen.types.get(*element), codegen.types)
            {
                let rhs_is_tensor = rhs.ty.is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Tensor(..)
                    )
                });
                let helper = match (is_pointer_option_carrier(codegen, *inner), rhs_is_tensor) {
                    (true, true) => {
                        &radix_codegen_shared::runtime_api::TENSOR_COALESCE_OPTIONAL_PTR_TENSOR
                    }
                    (true, false) => {
                        &radix_codegen_shared::runtime_api::TENSOR_COALESCE_OPTIONAL_PTR
                    }
                    (false, true) => {
                        &radix_codegen_shared::runtime_api::TENSOR_COALESCE_OPTIONAL_TENSOR
                    }
                    (false, false) => &radix_codegen_shared::runtime_api::TENSOR_COALESCE_OPTIONAL,
                };
                writer.write(&codegen.rt_helper(helper)?);
                writer.write("(");
                generate_expr(codegen, lhs, writer)?;
                writer.write(", ");
                if rhs_is_tensor {
                    generate_expr(codegen, rhs, writer)?;
                } else {
                    generate_expr_for_go_type(codegen, rhs, *inner, writer)?;
                }
                writer.write(")");
            } else {
                super::generate_narrowed_use_expr(codegen, lhs, writer)?;
            }
        }
        Some(Type::Option(_)) => {
            let ret_ty = expr_return_type(expr, codegen)?;
            let returns_option = matches!(
                expr.ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
                Some(Type::Option(_))
            );
            writer.write("func() ");
            writer.write(&ret_ty);
            writer.write(" { v := ");
            generate_expr(codegen, lhs, writer)?;
            writer.write("; if v != nil { return ");
            // A genus is already the pointer: the present value is `v` itself.
            if returns_option || lhs.ty.is_some_and(|ty| is_genus_type(codegen, ty)) {
                writer.write("v");
            } else {
                writer.write("*v");
            }
            writer.write(" }; return ");
            if let Some(ret_ty) = expr.ty {
                generate_expr_for_go_type(codegen, rhs, ret_ty, writer)?;
            } else {
                generate_expr(codegen, rhs, writer)?;
            }
            writer.write(" }()");
        }
        Some(Type::Primitive(Primitive::None)) => {
            generate_expr(codegen, rhs, writer)?;
        }
        // An `optional` parameter keeps `*T` storage while its use-site type is
        // the payload type: it can still be absent, so the nil test and the
        // fallback stay. (When a null check narrowed it, the test is true and
        // the fallback never runs.)
        Some(_)
            if matches!(&lhs.kind, HirExpressionKind::Path(def)
                if codegen.binding_stores_option(*def) && !codegen.is_deref_path(*def)) =>
        {
            let ret_ty = expr_return_type(expr, codegen)?;
            writer.write("func() ");
            writer.write(&ret_ty);
            writer.write(" { v := ");
            generate_expr(codegen, lhs, writer)?;
            writer.write("; if v != nil { return ");
            if lhs.ty.is_some_and(|ty| is_genus_type(codegen, ty)) {
                writer.write("v");
            } else {
                writer.write("*v");
            }
            writer.write(" }; return ");
            if let Some(ret_ty) = expr.ty {
                generate_expr_for_go_type(codegen, rhs, ret_ty, writer)?;
            } else {
                generate_expr(codegen, rhs, writer)?;
            }
            writer.write(" }()");
        }
        // A left side the checker narrowed to its payload reads through the
        // pointer storage; the fallback can never run.
        _ => super::generate_narrowed_use_expr(codegen, lhs, writer)?,
    }
    Ok(())
}
pub(super) fn field_type_is_option(
    codegen: &GoCodegen<'_>,
    object_ty: radix_types::TypeId,
    field: radix_lexer::Symbol,
) -> bool {
    // Sponte fields, explicit option-typed fields and genus-typed fields all use
    // pointer-shaped Go storage, so optional chaining must not add another
    // address layer.
    match normalize_receiver_type(codegen.types.get(object_ty), codegen.types) {
        Type::Struct(def_id) => {
            codegen.struct_field_is_sponte(*def_id, field)
                || codegen
                    .struct_field_type(*def_id, field)
                    .is_some_and(|field_ty| {
                        matches!(
                            normalize_receiver_type(codegen.types.get(field_ty), codegen.types),
                            Type::Option(_)
                        ) || is_genus_type(codegen, field_ty)
                    })
        }
        _ => false,
    }
}

pub(super) fn field_type_is_option_through_options(
    codegen: &GoCodegen<'_>,
    mut object_ty: radix_types::TypeId,
    field: radix_lexer::Symbol,
) -> bool {
    loop {
        match normalize_receiver_type(codegen.types.get(object_ty), codegen.types) {
            Type::Option(inner) => object_ty = *inner,
            _ => return field_type_is_option(codegen, object_ty, field),
        }
    }
}
/// An `optional` parameter: `*T` storage under its payload type, so it can be
/// absent wherever it is read.
fn is_stored_option_path(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(&expr.kind, HirExpressionKind::Path(def)
        if codegen.binding_stores_option(*def) && !codegen.is_deref_path(*def))
}

/// Whether an optional result is carried as a fresh `*T` over the value. An
/// optional genus is the genus pointer itself, so its value is returned as is.
fn expr_wraps_option_pointer(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Option(inner)) => !is_genus_type(codegen, *inner),
        _ => false,
    }
}

/// A called optional member is a method invocation, not a method field read.
/// Keep the receiver capture outside the guard and all arguments inside it.
/// Only declared value-returning methods use this path; callable
/// fields and the other call protocols retain their existing lowering.
pub(super) fn try_generate_optional_method_call(
    codegen: &GoCodegen<'_>,
    callee: &HirExpression,
    args: &[radix_hir::HirCallArg],
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::OptionalChain(object, radix_hir::HirOptionalChainKind::Member(method)) =
        &callee.kind
    else {
        return Ok(false);
    };
    let Some(object_ty) = object.ty else {
        return Ok(false);
    };
    let receiver_ty = normalize_receiver_type(codegen.types.get(object_ty), codegen.types);
    let receiver_ty = match receiver_ty {
        Type::Option(inner) => normalize_receiver_type(codegen.types.get(*inner), codegen.types),
        other => other,
    };
    let Type::Struct(genus) = receiver_ty else {
        return Ok(false);
    };
    let Some(def) = codegen.genus_method_def_id(*genus, *method) else {
        return Ok(false);
    };
    let Some(result_ty) = codegen.function_ret_ty(def) else {
        return Ok(false);
    };
    if matches!(
        normalize_receiver_type(codegen.types.get(result_ty), codegen.types),
        Type::Primitive(Primitive::Void)
    ) || codegen.is_failable_def(def)
        || codegen.generator_yield_ty(def).is_some()
    {
        return Ok(false);
    }
    let Some(params) = codegen.genus_method_params(*genus, *method) else {
        return Ok(false);
    };
    let receiver = codegen.temp_name('r', expr.id.0);
    let result = codegen.temp_name('v', expr.id.0);
    writer.write("func() ");
    writer.write(&expr_return_type(expr, codegen)?);
    writer.write(" { ");
    writer.write(&receiver);
    writer.write(" := ");
    generate_expr(codegen, object, writer)?;
    writer.write("; if ");
    writer.write(&receiver);
    writer.write(" == nil { return nil }; ");
    writer.write(&result);
    writer.write(" := ");
    writer.write(&receiver);
    writer.write(".");
    writer.write(&capitalize(codegen.resolve_symbol(*method)));
    writer.write("(");
    super::call::generate_direct_call_args_with_optional_params(
        codegen, params, args, None, writer,
    )?;
    writer.write("); return ");
    // Optional method results and genus pointers already carry absence. Only
    // a plain value needs the extra pointer used by its optional result slot.
    let returns_option = matches!(
        normalize_receiver_type(codegen.types.get(result_ty), codegen.types),
        Type::Option(_)
    );
    if expr_wraps_option_pointer(codegen, expr) && !returns_option {
        writer.write("&");
    }
    writer.write(&result);
    writer.write(" }()");
    Ok(true)
}

fn optional_call_returns_option(codegen: &GoCodegen<'_>, object: &HirExpression) -> bool {
    let Some(object_ty) = object.ty else {
        return false;
    };
    let callable_ty = match normalize_receiver_type(codegen.types.get(object_ty), codegen.types) {
        Type::Option(inner) => normalize_receiver_type(codegen.types.get(*inner), codegen.types),
        callable => callable,
    };
    matches!(callable_ty, Type::Func(sig) if matches!(
        normalize_receiver_type(codegen.types.get(sig.ret), codegen.types),
        Type::Option(_)
    ))
}

#[allow(clippy::too_many_lines)]
pub(super) fn generate_optional_chain_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    chain: &radix_hir::HirOptionalChainKind,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Optional chain lowering is intentionally local and fail-soft: each step
    // checks the Go shape it needs and returns nil when the value is absent or
    // dynamic access cannot be proven.
    let ret_ty = expr_return_type(expr, codegen)?;
    writer.write("func() ");
    writer.write(&ret_ty);
    writer.write(" { ");
    match chain {
        radix_hir::HirOptionalChainKind::Member(field) => {
            writer.write("v := ");
            generate_expr(codegen, object, writer)?;
            if is_stored_option_path(codegen, object)
                && let Some(object_ty) = object.ty
                && is_genus_type(codegen, object_ty)
            {
                // An absent optional genus parameter is a nil pointer.
                writer.write("; if v == nil { return nil }; ");
                if !field_type_is_option_through_options(codegen, object_ty, *field)
                    && expr_wraps_option_pointer(codegen, expr)
                {
                    writer.write("return &v.");
                } else {
                    writer.write("return v.");
                }
                writer.write(&capitalize(codegen.resolve_symbol(*field)));
            } else if let Some(object_ty) = object.ty {
                match normalize_receiver_type(codegen.types.get(object_ty), codegen.types) {
                    Type::Option(inner) => {
                        if let Type::Map(_, value_ty) =
                            normalize_receiver_type(codegen.types.get(*inner), codegen.types)
                        {
                            writer.write("; if v == nil { return nil }; ");
                            writer.write("base := *v; ");
                            writer.write("value, ok := base[");
                            writer.write(&format!("{:?}", codegen.resolve_symbol(*field)));
                            writer.write("]; if !ok { return nil }; ");
                            if let Some(assert_ty) =
                                asserted_map_value_type(*value_ty, expr.ty, codegen)
                            {
                                writer.write("typed := value.(");
                                writer.write(&types::type_to_go(codegen, assert_ty)?);
                                writer.write("); ");
                                if expr_wraps_option_pointer(codegen, expr) {
                                    writer.write("return &typed");
                                } else {
                                    writer.write("return typed");
                                }
                            } else if expr_wraps_option_pointer(codegen, expr) {
                                writer.write("wrapped := value; return &wrapped");
                            } else {
                                writer.write("return value");
                            }
                        } else {
                            writer.write("; if v == nil { return nil }; ");
                            let field_name = capitalize(codegen.resolve_symbol(*field));
                            // A field already carried as an option pointer is the
                            // optional value itself; only a plain field is boxed.
                            if !field_type_is_option_through_options(codegen, *inner, *field)
                                && expr_wraps_option_pointer(codegen, expr)
                            {
                                writer.write("return &v.");
                            } else {
                                writer.write("return v.");
                            }
                            writer.write(&field_name);
                        }
                    }
                    other => match other {
                        Type::Map(_, value_ty) => {
                            writer.write("; ");
                            writer.write("value, ok := v[");
                            writer.write(&format!("{:?}", codegen.resolve_symbol(*field)));
                            writer.write("]; if !ok { return nil }; ");
                            if let Some(assert_ty) =
                                asserted_map_value_type(*value_ty, expr.ty, codegen)
                            {
                                writer.write("typed := value.(");
                                writer.write(&types::type_to_go(codegen, assert_ty)?);
                                writer.write("); ");
                                if expr_wraps_option_pointer(codegen, expr) {
                                    writer.write("return &typed");
                                } else {
                                    writer.write("return typed");
                                }
                            } else if expr_wraps_option_pointer(codegen, expr) {
                                writer.write("wrapped := value; return &wrapped");
                            } else {
                                writer.write("return value");
                            }
                        }
                        Type::Primitive(Primitive::Unknown | Primitive::None) => {
                            writer.write("; if v == nil { return nil }; ");
                            writer.write("m, ok := v.(map[string]any); if !ok { return nil }; ");
                            writer.write("value, ok := m[");
                            writer.write(&format!("{:?}", codegen.resolve_symbol(*field)));
                            writer.write("]; if !ok { return nil }; ");
                            if expr_wraps_option_pointer(codegen, expr) {
                                writer.write("wrapped := value; return &wrapped");
                            } else {
                                writer.write("return value");
                            }
                        }
                        _ => {
                            writer.write("; ");
                            let field_name = capitalize(codegen.resolve_symbol(*field));
                            if field_type_is_option(codegen, object_ty, *field) {
                                writer.write("return v.");
                                writer.write(&field_name);
                            } else {
                                writer.write("return &v.");
                                writer.write(&field_name);
                            }
                        }
                    },
                }
            } else {
                writer.write("return nil");
            }
        }
        radix_hir::HirOptionalChainKind::Index(index) => {
            if is_stored_option_path(codegen, object)
                || object.ty.is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Option(_)
                    )
                })
            {
                writer.write("itemsPtr := ");
                generate_expr(codegen, object, writer)?;
                writer.write("; if itemsPtr == nil { return nil }; items := *itemsPtr");
            } else {
                writer.write("items := ");
                generate_expr(codegen, object, writer)?;
            }
            writer.write("; idx := ");
            generate_expr(codegen, index, writer)?;
            // WHY: a tabula receiver is a keyed lookup (absent key is none);
            // the bounds check below only fits a list.
            if optional_index_receiver_is_map(codegen, object) {
                if expr_wraps_option_pointer(codegen, expr) {
                    writer.write("; v, ok := items[idx]; if !ok { return nil }; return &v");
                } else {
                    writer.write("; v, ok := items[idx]; if !ok { return nil }; return v");
                }
            } else {
                writer.write("; if idx < 0 || idx >= len(items) { return nil }; return ");
                if expr_wraps_option_pointer(codegen, expr) {
                    writer.write("&");
                }
                writer.write("items[idx]");
            }
        }
        radix_hir::HirOptionalChainKind::Call(args) => {
            let call_returns_option = optional_call_returns_option(codegen, object);
            writer.write("fn := ");
            generate_expr(codegen, object, writer)?;
            // WHY: an optional function value is a pointer to the function
            // (`*func(int) int`), so the call dereferences it after the nil check.
            let callee_is_pointer = object.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Option(_)
                )
            });
            if callee_is_pointer {
                writer.write("; if fn == nil { return nil }; result := (*fn)(");
            } else {
                writer.write("; if fn == nil { return nil }; result := fn(");
            }
            super::call::generate_optional_chain_call_args(codegen, object, args, writer)?;
            writer.write("); ");
            if expr_wraps_option_pointer(codegen, expr) && !call_returns_option {
                writer.write("return &result");
            } else {
                writer.write("return result");
            }
        }
    }
    writer.write(" }()");
    Ok(())
}
fn optional_index_receiver_is_map(codegen: &GoCodegen<'_>, object: &HirExpression) -> bool {
    object.ty.is_some_and(|ty| {
        let ty = normalize_receiver_type(codegen.types.get(ty), codegen.types);
        let inner = match ty {
            Type::Option(inner) => {
                normalize_receiver_type(codegen.types.get(*inner), codegen.types)
            }
            other => other,
        };
        matches!(inner, Type::Map(..))
    })
}

/// The guarded payload read of `x!`: capture the optional pointer once, take
/// the shared `unwrap of none` abort on absence, and dereference the guard's
/// result at the use site. The guard returns the pointer itself, so member,
/// index, and call-receiver spellings after the dereference stay valid Go.
pub(super) fn write_guarded_optional_deref(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let object_ty = object.ty.ok_or_else(|| CodegenError {
        message: "non-null subject type unresolved".to_owned(),
        args: Vec::new(),
    })?;
    // `type_to_go` spells the storage type itself (`*T`, and a genus
    // payload's own pointer `*Genus`), so the guard returns it unchanged.
    let ptr_go = types::type_to_go(codegen, object_ty)?;
    writer.write("(*func() ");
    writer.write(&ptr_go);
    writer.write(" { p := ");
    generate_expr(codegen, object, writer)?;
    writer.write("; if p == nil { ");
    writer.write(&crate::trap_form::fail(codegen, "unwrap of none"));
    writer.write(" }; return p }())");
    Ok(())
}

pub(super) fn generate_non_null_expr(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    chain: &radix_hir::HirNonNullKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: Go has no non-null assertion. An optional payload is pointer
    // storage, and the dereference is guarded: the nil check aborts with the
    // shared `unwrap of none` wording instead of a native Go nil-dereference
    // panic. Struct pointers auto-dereference on member access and stay as
    // written.
    let object_is_pointer = matches!(
        object
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Option(_))
    );
    if object_is_pointer {
        write_guarded_optional_deref(codegen, object, writer)?;
    } else {
        generate_expr(codegen, object, writer)?;
    }
    match chain {
        radix_hir::HirNonNullKind::Value => {}
        radix_hir::HirNonNullKind::Member(field) => {
            if matches!(
                object
                    .ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
                Some(Type::Map(_, _))
            ) {
                writer.write("[");
                writer.write(&format!("{:?}", codegen.resolve_symbol(*field)));
                writer.write("]");
            } else {
                writer.write(".");
                writer.write(&capitalize(codegen.resolve_symbol(*field)));
            }
        }
        radix_hir::HirNonNullKind::Index(index) => {
            if super::access::object_is_vector(codegen, object) {
                writer.write(".ReadAt(int(");
                generate_expr(codegen, index, writer)?;
                writer.write("))");
            } else {
                writer.write("[");
                generate_expr(codegen, index, writer)?;
                writer.write("]");
            }
        }
        radix_hir::HirNonNullKind::Call(args) => {
            writer.write("(");
            for (idx, arg) in args.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                generate_expr(codegen, &arg.expr, writer)?;
            }
            writer.write(")");
        }
    }
    Ok(())
}

pub(super) fn generate_option_wrapped_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    inner_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Only wrap plain values. Nil literals and expressions that already produce
    // the native pointer optional representation are emitted unchanged.
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil))
        || expr_is_native_option_value(expr, codegen)
    {
        return generate_expr(codegen, expr, writer);
    }

    // A genus is already the nilable `*T`: an optional genus is the value.
    if is_genus_type(codegen, inner_ty) {
        return generate_expr_for_go_type(codegen, expr, inner_ty, writer);
    }

    let inner_go_ty = types::type_to_go(codegen, inner_ty)?;
    writer.write("func() *");
    writer.write(&inner_go_ty);
    writer.write(" { var v ");
    writer.write(&inner_go_ty);
    writer.write(" = ");
    // The wrapped value is generated against the payload type, not the
    // optional slot it lands in (a list literal needs `[]T`, not `[]any`).
    // A written numeric literal carries no static type of its own here, and
    // Go's `:=` default (`int` / `float64`) is not the sized payload carrier,
    // so the payload conversion is spelled explicitly.
    let needs_carrier = written_numeric_literal(expr)
        && matches!(
            normalize_receiver_type(codegen.types.get(inner_ty), codegen.types),
            Type::SizedNumeric(_, _) | Type::PolicyFloat(_, _)
        );
    if needs_carrier {
        writer.write(&inner_go_ty);
        writer.write("(");
    }
    generate_expr_for_go_type(codegen, expr, inner_ty, writer)?;
    if needs_carrier {
        writer.write(")");
    }
    writer.write("; return &v }()");
    Ok(())
}

/// Emit a list or optional-list expression as its shared `*[]T` carrier
/// pointer. Preserves existing pointers for shared list locals, optional list
/// bindings, promoted forwarding calls, `coalesce`, `if`, and block tails;
/// allocates a fresh header with `faberListRef(...)` for any other value.
pub(crate) fn generate_list_ref_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Nil) => {
            writer.write("nil");
            Ok(())
        }
        HirExpressionKind::Path(def_id)
            if codegen.is_shared_list(*def_id) || path_binding_stores_option(codegen, *def_id) =>
        {
            writer.write(codegen.resolve_def(*def_id));
            Ok(())
        }
        HirExpressionKind::Call(callee, type_args, args, None)
            if matches!(
                &callee.kind,
                HirExpressionKind::Path(def_id) if codegen.is_shared_list_return_fn(*def_id)
            ) =>
        {
            super::call::generate_call_expr(codegen, callee, type_args, args, expr.id, writer)
        }
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
            if expr.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Option(_)
                )
            }) && call_emits_optional_pointer(codegen, expr) =>
        {
            generate_expr(codegen, expr, writer)
        }
        HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value)
            if object.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Option(_)
                )
            }) =>
        {
            let ptr_go = list_ref_go_type(codegen, expr, Some(object))?;
            writer.write("func() ");
            writer.write(&ptr_go);
            writer.write(" { p := ");
            generate_list_ref_expr(codegen, object, writer)?;
            writer.write("; if p == nil { ");
            writer.write(&crate::trap_form::fail(codegen, "unwrap of none"));
            writer.write(" }; return p }()");
            Ok(())
        }
        HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, lhs, rhs) => {
            let lhs_is_none = lhs.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Primitive(Primitive::None)
                )
            });
            if lhs_is_none {
                return generate_list_ref_expr(codegen, rhs, writer);
            }
            let lhs_is_option = lhs.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Option(_)
                )
            }) || matches!(
                lhs.kind,
                HirExpressionKind::Path(def_id) if path_binding_stores_option(codegen, def_id)
            );
            if !lhs_is_option {
                return generate_list_ref_expr(codegen, lhs, writer);
            }
            let ptr_go = list_ref_go_type(codegen, expr, Some(lhs))?;
            writer.write("func() ");
            writer.write(&ptr_go);
            writer.write(" { v := ");
            generate_list_ref_expr(codegen, lhs, writer)?;
            writer.write("; if v != nil { return v }; return ");
            generate_list_ref_expr(codegen, rhs, writer)?;
            writer.write(" }()");
            Ok(())
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block,
        } if then_block.expr.is_some() && else_block.as_ref().is_none_or(|b| b.expr.is_some()) => {
            let fallback_expr = then_block.expr.as_deref();
            let ptr_go = list_ref_go_type(codegen, expr, fallback_expr)?;
            writer.write("func() ");
            writer.write(&ptr_go);
            writer.write(" { if ");
            generate_narrowed_use_expr(codegen, cond, writer)?;
            writer.write(" ");
            write_list_ref_block(codegen, then_block, writer)?;
            if let Some(else_block) = else_block {
                writer.write(" else ");
                write_list_ref_block(codegen, else_block, writer)?;
            } else {
                writer.write(" else { return nil }");
            }
            writer.write(" }()");
            Ok(())
        }
        HirExpressionKind::Block(block) if block.expr.is_some() => {
            let ptr_go = list_ref_go_type(codegen, expr, block.expr.as_deref())?;
            writer.write("func() ");
            writer.write(&ptr_go);
            writer.write(" ");
            write_list_ref_block(codegen, block, writer)?;
            writer.write("()");
            Ok(())
        }
        _ => {
            writer.write("faberListRef(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
            Ok(())
        }
    }
}

fn write_list_ref_block(
    codegen: &GoCodegen<'_>,
    block: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        for stmt in &block.statements {
            if result.is_err() {
                return;
            }
            result = crate::stmt::generate_stmt(codegen, stmt, writer, None);
        }
        if result.is_ok()
            && let Some(tail) = &block.expr
        {
            writer.write("return ");
            result = generate_list_ref_expr(codegen, tail, writer);
            writer.newline();
        }
    });
    result?;
    writer.write("}");
    Ok(())
}

fn list_ref_go_type(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    fallback: Option<&HirExpression>,
) -> Result<String, CodegenError> {
    let ty = expr
        .ty
        .or_else(|| fallback.and_then(|item| item.ty))
        .ok_or_else(|| CodegenError {
            message: "shared list carrier type unresolved".to_owned(),
            args: Vec::new(),
        })?;
    let (_, payload) = codegen.types.peel_access_marker(ty);
    let inner = match normalize_receiver_type(codegen.types.get(payload), codegen.types) {
        Type::Option(inner) => *inner,
        _ => payload,
    };
    let inner_go = types::type_to_go(codegen, inner)?;
    Ok(format!("*{inner_go}"))
}
