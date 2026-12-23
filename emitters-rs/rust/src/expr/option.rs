//! Optional access lowering for Faber nullable values.
//!
//! Nullable Faber types are represented through Rust `Option` at this boundary.
//! Optional chaining maps to `as_ref().map(...)` or `and_then(...)`, while
//! non-null assertions map to `faber::trap::some(...)` before applying the requested
//! member, index, or call. The emitted code is explicit about cloning because
//! optional access returns owned values in the current HIR contracts. Binary
//! coalescing is lowered in the sibling operator module because it is parsed as
//! `HirBinOp::Coalesce`, but it shares the same `Option<T>` storage model.
//!
//! EDGE CASES
//! ==========
//! - Ordinary optional member and index access borrow the option, then clone the
//!   selected value; an inferred borrowed call argument keeps a member reference.
//! - Optional call uses `and_then` with `Some(...)`; it does not infer or flatten
//!   arbitrary user-returned nullable contracts beyond that shape.
//! - Non-null assertions intentionally panic with a stable message if a value is
//!   `None`.

use super::super::type_shape::{option_inner_or_self, type_from_id, type_id_is_option};
use super::trap_form::{self, TrapKind};
use super::{
    CodegenError, DefId, ExprEmitter, HirExpression, HirExpressionKind, HirLiteral, HirNonNullKind,
    HirOptionalChainKind, Primitive, RustCodegen, Symbol, Type, TypeId, TypeTable,
};
use radix_codegen_shared::hygiene;

const OPTIONAL: &str = hygiene::OPTIONAL;
const RECEIVER: &str = hygiene::OPTIONAL_RECEIVER;

pub(super) fn generate_optional_chain_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    chain: &HirOptionalChainKind,
) -> Result<(), CodegenError> {
    generate_optional_chain_expr_with_ownership(emitter, object, chain, true)
}

pub(super) fn generate_borrowed_optional_member_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::OptionalChain(object, chain @ HirOptionalChainKind::Member(field)) =
        &expr.kind
    else {
        return Ok(false);
    };
    // A borrow from a cell cannot escape the Option mapping closure. The
    // caller can instead borrow the resulting owned temporary for the call.
    if non_null_member_is_shared(emitter, object, *field) {
        return Ok(false);
    }
    generate_optional_chain_expr_with_ownership(emitter, object, chain, false)?;
    Ok(true)
}

fn generate_optional_chain_expr_with_ownership(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    chain: &HirOptionalChainKind,
    owned: bool,
) -> Result<(), CodegenError> {
    let object_is_option = expr_type_is_option(object, emitter.types);
    let value_is_option =
        optional_chain_value_is_option(emitter.codegen, object, chain, emitter.types);

    if optional_chain_inner_type(object, emitter.types).is_some_and(|ty| {
        matches!(
            type_from_id(ty, emitter.types),
            Type::Primitive(Primitive::None)
        )
    }) {
        emitter
            .writer
            .write(&format!("None::<{}>", emitter.codegen.value_rust_ident()));
        return Ok(());
    }

    match chain {
        HirOptionalChainKind::Member(field) => {
            if generate_optional_map_member_expr(
                emitter,
                object,
                *field,
                object_is_option,
                value_is_option,
            )? {
                return Ok(());
            }

            let boxed = super::access::boxed_field_of_object(emitter, object, *field);
            let shared = non_null_member_is_shared(emitter, object, *field);
            if object_is_option {
                emitter.writer.write("(");
                emitter.expr(object)?;
                if value_is_option {
                    emitter.writer.write(").as_ref().and_then(|");
                } else {
                    emitter.writer.write(").as_ref().map(|");
                }
                emitter.writer.write(OPTIONAL);
                emitter.writer.write("| ");
                if owned {
                    write_boxed_open(emitter, boxed);
                } else {
                    write_boxed_borrowed_open(emitter, boxed, value_is_option);
                }
                emitter.writer.write(OPTIONAL);
                emitter.writer.write(".");
                emitter
                    .writer
                    .write(&emitter.codegen.rust_field_ident(*field));
                if shared {
                    emitter.writer.write(".borrow().clone()");
                } else if owned {
                    write_boxed_cloned_close(emitter, boxed);
                } else {
                    write_boxed_borrowed_close(emitter, boxed, value_is_option);
                }
                emitter.writer.write(")");
            } else {
                if !value_is_option {
                    emitter.writer.write("Some(");
                }
                if owned {
                    write_boxed_open(emitter, boxed);
                } else {
                    write_boxed_borrowed_open(emitter, boxed, value_is_option);
                }
                emitter.expr(object)?;
                emitter.writer.write(".");
                emitter
                    .writer
                    .write(&emitter.codegen.rust_field_ident(*field));
                if shared {
                    emitter.writer.write(".borrow().clone()");
                } else if owned {
                    write_boxed_cloned_close(emitter, boxed);
                } else {
                    write_boxed_borrowed_close(emitter, boxed, value_is_option);
                }
                if !value_is_option {
                    emitter.writer.write(")");
                }
            }
        }
        HirOptionalChainKind::Index(index) => {
            generate_optional_index_expr(emitter, object, index, object_is_option)?;
        }
        HirOptionalChainKind::Call(args) => {
            // WHY: the option is borrowed, not consumed: an optional function
            // value (`Option<Rc<dyn Fn>>`) is called more than once.
            let call_returns_option = optional_call_returns_option(object, emitter.types);
            let capture =
                object_is_option && args.iter().any(|arg| !arg.expr.is_effect_free_operand());
            if capture {
                write_receiver_capture_open(emitter, object)?;
            }
            if object_is_option {
                if capture {
                    emitter.writer.write(RECEIVER);
                } else {
                    emitter.writer.write("(");
                    emitter.expr(object)?;
                    emitter.writer.write(")");
                }
                emitter
                    .writer
                    .write(&format!(".as_ref().and_then(|{OPTIONAL}| "));
                if !call_returns_option {
                    emitter.writer.write("Some(");
                }
                emitter.writer.write(OPTIONAL);
                emitter.writer.write("(");
            } else {
                if !call_returns_option {
                    emitter.writer.write("Some(");
                }
                emitter.writer.write("(");
                emitter.expr(object)?;
                emitter.writer.write(")(");
            }
            generate_optional_chain_call_args(emitter, object, args)?;
            emitter.writer.write(")");
            if !call_returns_option {
                emitter.writer.write(")");
            }
            if object_is_option {
                emitter.writer.write(")");
            }
            if capture {
                emitter.writer.write(" }");
            }
        }
    }
    Ok(())
}

/// WHY: the receiver is evaluated first and tested before the operands run, so
/// an operand that reassigns the receiver's place (or holds its cell borrowed)
/// cannot change which value the chain applies to.
fn write_receiver_capture_open(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write(&format!("{{ let {RECEIVER} = ("));
    emitter.expr(object)?;
    emitter.writer.write(").clone(); ");
    Ok(())
}

/// The resolved target of an optional-chain method call (`object?.method(..)`).
///
/// A locally declared genus method on the option's payload type, with the
/// receiver convention the emitted `impl` block gives it.
pub(super) struct OptionalMethodTarget {
    /// Definition of the invoked genus method.
    def_id: DefId,
    /// The option's payload type: the method's receiver type at this call.
    payload_ty: TypeId,
    /// The emitted method takes `&mut self`.
    mutates_receiver: bool,
}

/// Resolve `object?.method(..)` when `method` names a genus method this
/// module declares on the option's payload type.
///
/// `None` leaves the callee on the generic member-read path: a callable
/// field, an imported genus, a failable or async method (whose outcome
/// emission an option combinator cannot host), or an owned receiver that
/// consumes the payload.
pub(super) fn optional_method_call_target(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    method: Symbol,
) -> Option<OptionalMethodTarget> {
    if !expr_type_is_option(object, emitter.types) {
        return None;
    }
    let payload_ty = optional_chain_inner_type(object, emitter.types)?;
    let def_id = emitter
        .codegen
        .payload_method_call_def(payload_ty, method)?;
    if emitter.codegen.is_failable_def(def_id) || emitter.codegen.is_async_def(def_id) {
        return None;
    }
    let struct_def = crate::method_calls::struct_def_of_type(payload_ty, emitter.types)?;
    let strukt = emitter.codegen.heritage().struct_item(struct_def)?;
    let method_item = strukt.methods.iter().find(|m| m.def_id == def_id)?;
    let siblings: Vec<&radix_hir::HirMethod> = strukt.methods.iter().collect();
    let mutates_receiver = match crate::decl::trait_method_receiver(
        emitter.codegen,
        struct_def,
        method_item,
        &siblings,
    ) {
        "&self" => false,
        "&mut self" => true,
        // An owned receiver consumes the payload; the member path keeps its
        // behavior for it.
        _ => return None,
    };
    Some(OptionalMethodTarget {
        def_id,
        payload_ty,
        mutates_receiver,
    })
}

/// Emit `object?.method(args)` as an option combinator over the guarded
/// method call: `map` for a plain return, `and_then` when the method already
/// returns an optional value, so the chain result stays flat exactly like the
/// semantic wrap. A mutating receiver borrows the captured payload mutably;
/// effectful arguments force the receiver capture first, like an optional
/// call (the reference lowering reads the receiver value once, before the
/// operands run, and the mutation lands on that copy).
pub(super) fn generate_optional_method_call_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    object: &HirExpression,
    method: Symbol,
    target: &OptionalMethodTarget,
    type_args: &[TypeId],
    args: &[radix_hir::HirCallArg],
) -> Result<(), CodegenError> {
    let capture =
        target.mutates_receiver || args.iter().any(|arg| !arg.expr.is_effect_free_operand());
    if capture {
        write_receiver_capture_open(emitter, object)?;
        emitter.writer.write(RECEIVER);
    } else {
        emitter.writer.write("(");
        emitter.expr(object)?;
        emitter.writer.write(")");
    }
    let returns_option = emitter
        .codegen
        .function_return_ty(target.def_id)
        .is_some_and(|ret| type_id_is_option(ret, emitter.types));
    emitter.writer.write(if target.mutates_receiver {
        ".as_mut()."
    } else {
        ".as_ref()."
    });
    emitter
        .writer
        .write(if returns_option { "and_then" } else { "map" });
    emitter.writer.write(&format!("(|{OPTIONAL}| {OPTIONAL}."));
    emitter.writer.write(&emitter.codegen.rust_ident(method));
    super::call::write_explicit_type_args(emitter, call_id, type_args, Some(target.def_id));
    emitter.writer.write("(");
    if let Some(params) = emitter.codegen.function_params(target.def_id) {
        super::call::generate_direct_call_args_with_optional_params(
            emitter,
            type_args,
            Some(target.payload_ty),
            params,
            args,
            None,
        )?;
    } else {
        for (index, arg) in args.iter().enumerate() {
            if index > 0 {
                emitter.writer.write(", ");
            }
            emitter.expr(&arg.expr)?;
        }
    }
    emitter.writer.write("))");
    if capture {
        emitter.writer.write(" }");
    }
    Ok(())
}

fn generate_optional_map_member_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
    object_is_option: bool,
    value_is_option: bool,
) -> Result<bool, CodegenError> {
    let Some(Type::Map(key_ty, _)) =
        optional_chain_inner_type(object, emitter.types).map(|ty| type_from_id(ty, emitter.types))
    else {
        return Ok(false);
    };
    if !matches!(
        type_from_id(key_ty, emitter.types),
        Type::Primitive(Primitive::String)
    ) {
        return Ok(false);
    }

    if object_is_option {
        emitter.writer.write("(");
        emitter.expr(object)?;
        emitter
            .writer
            .write(&format!(").as_ref().and_then(|{OPTIONAL}| {OPTIONAL}"));
        if emitter.codegen.uses_shared_collection_handles() {
            emitter.writer.write(".borrow()");
        }
        emitter.writer.write(".get(\"");
        emitter.writer.write(emitter.codegen.resolve_symbol(field));
        if value_is_option {
            emitter.writer.write("\").cloned().flatten())");
        } else {
            emitter.writer.write("\").cloned())");
        }
    } else {
        emitter.writer.write("(");
        emitter.expr(object)?;
        emitter.writer.write(")");
        if emitter.codegen.uses_shared_collection_handles() {
            emitter.writer.write(".borrow()");
        }
        emitter.writer.write(".get(\"");
        emitter.writer.write(emitter.codegen.resolve_symbol(field));
        if value_is_option {
            emitter.writer.write("\").cloned().flatten()");
        } else {
            emitter.writer.write("\").cloned()");
        }
    }

    Ok(true)
}

fn generate_optional_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    object_is_option: bool,
) -> Result<(), CodegenError> {
    if object_is_option {
        let capture = !index.is_effect_free_operand();
        let is_map = emitter.codegen.uses_shared_collection_handles()
            && optional_chain_inner_type(object, emitter.types)
                .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::Map(_, _)));
        if capture {
            write_receiver_capture_open(emitter, object)?;
            emitter.writer.write(RECEIVER);
        } else {
            emitter.writer.write("(");
            emitter.expr(object)?;
            emitter.writer.write(")");
        }
        emitter
            .writer
            .write(&format!(".as_ref().and_then(|{OPTIONAL}| {OPTIONAL}"));
        if is_map {
            emitter.writer.write(".borrow()");
        }
        emitter.writer.write(".get(");
        generate_optional_index_key(emitter, object, index)?;
        emitter.writer.write(").cloned())");
        if capture {
            emitter.writer.write(" }");
        }
        return Ok(());
    }

    let is_map = emitter.codegen.uses_shared_collection_handles()
        && optional_chain_inner_type(object, emitter.types)
            .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::Map(_, _)));
    emitter.writer.write("(");
    emitter.expr(object)?;
    emitter
        .writer
        .write(if is_map { ").borrow().get(" } else { ").get(" });
    generate_optional_index_key(emitter, object, index)?;
    emitter.writer.write(").cloned()");
    Ok(())
}

fn generate_optional_index_key(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if optional_chain_inner_type(object, emitter.types).is_some_and(|ty| {
        matches!(
            type_from_id(ty, emitter.types),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        )
    }) {
        return super::access::write_usize_cast(emitter, index);
    }

    // WHY: a string-literal key emits as `&str` and already satisfies
    // `HashMap<String, _>::get(&Q)`; adding `&` would yield `&&str` (E0277).
    // The plain tabula index applies the same rule.
    let string_literal_key = optional_chain_inner_type(object, emitter.types).is_some_and(|ty| {
        matches!(
            type_from_id(ty, emitter.types),
            Type::Map(key_ty, _)
                if matches!(
                    type_from_id(key_ty, emitter.types),
                    Type::Primitive(Primitive::String)
                )
        )
    }) && matches!(
        index.kind,
        HirExpressionKind::Literal(HirLiteral::String(_))
    );
    if !string_literal_key {
        emitter.writer.write("&");
    }
    emitter.expr(index)
}

fn optional_chain_value_is_option(
    codegen: &RustCodegen<'_>,
    object: &HirExpression,
    chain: &HirOptionalChainKind,
    types: &TypeTable,
) -> bool {
    match chain {
        HirOptionalChainKind::Member(field) => optional_chain_inner_type(object, types)
            .is_some_and(|ty| match type_from_id(ty, types) {
                Type::Struct(def_id) => codegen.struct_field_stores_option(def_id, *field, types),
                Type::Map(_, value_ty) => type_id_is_option(value_ty, types),
                _ => false,
            }),
        HirOptionalChainKind::Index(_) => {
            optional_chain_inner_type(object, types).is_some_and(|ty| {
                match type_from_id(ty, types) {
                    Type::Array(elem) | Type::Map(_, elem) => type_id_is_option(elem, types),
                    _ => false,
                }
            })
        }
        HirOptionalChainKind::Call(_) => optional_call_returns_option(object, types),
    }
}

fn optional_call_returns_option(object: &HirExpression, types: &TypeTable) -> bool {
    let Some(ty) = object.ty else {
        return false;
    };
    let callable_ty = option_inner_or_self(ty, types);
    matches!(type_from_id(callable_ty, types), Type::Func(sig) if type_id_is_option(sig.ret, types))
}

fn generate_optional_chain_call_args(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    args: &[radix_hir::HirCallArg],
) -> Result<(), CodegenError> {
    let target_types = object.ty.and_then(|ty| {
        let callable_ty = option_inner_or_self(ty, emitter.types);
        match type_from_id(callable_ty, emitter.types) {
            Type::Func(sig) => Some(sig.params.iter().map(|param| param.ty).collect::<Vec<_>>()),
            _ => None,
        }
    });
    if let Some(target_types) = target_types {
        super::call::generate_call_args_with_target_types_and_modes(
            emitter,
            &target_types,
            &[],
            args,
        )
    } else {
        for (index, arg) in args.iter().enumerate() {
            if index > 0 {
                emitter.writer.write(", ");
            }
            emitter.expr(&arg.expr)?;
        }
        Ok(())
    }
}

fn optional_chain_inner_type(expr: &HirExpression, types: &TypeTable) -> Option<TypeId> {
    // WHY: `expr_type_is_option` treats a nullable `Union([T, nihil])` as
    // option storage, so the inner type must unwrap it the same way.
    Some(option_inner_or_self(expr.ty?, types))
}

pub(super) fn expr_type_is_option(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| type_id_is_option(ty, types))
}

/// Read nullable elements through the index's own bounds check before testing
/// their payload. `get().cloned()` otherwise returns `Option<Option<T>>`.
fn write_asserted_object(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Index(base, index) = &object.kind
        && let Some(base_ty) = base.ty
    {
        let base_ty = emitter.types.peel_access_marker(base_ty).1;
        let element = match type_from_id(base_ty, emitter.types) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => Some(element),
            _ => None,
        };
        if element.is_some_and(|ty| emitter.types.nullable_inner(ty).is_some()) {
            return super::access::generate_index_expr_with_emitter(emitter, base, index, None);
        }
    }
    emitter.expr(object)
}

/// Emit the bare assertion `object!` as a method receiver: the payload of an
/// `Option` storage, trapping with the shared non-null failure text. A
/// mutating receiver borrows the stored value (`as_mut`) so the mutation
/// lands on `object`, not a temporary.
pub(super) fn write_non_null_value(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    object_is_option: bool,
    mutable: bool,
) -> Result<(), CodegenError> {
    if !object_is_option {
        // A null-probe-narrowed binding keeps `Option<T>` storage under a
        // non-option use-site type; `h!` over it is the narrowed unwrap, not
        // the bare `Option` (need 9709e16f).
        if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, object) {
            return if mutable {
                emitter.generate_narrowed_use_mut(object)
            } else {
                emitter.generate_narrowed_use(object)
            };
        }
        return emitter.expr(object);
    }
    emitter.writer.write(&trap_form::some_open());
    emitter.writer.write("(");
    write_asserted_object(emitter, object)?;
    emitter
        .writer
        .write(if mutable { ").as_mut()" } else { ").as_ref()" });
    emitter
        .writer
        .write(&trap_form::some_close(TrapKind::Nonnull));
    Ok(())
}

pub(super) fn non_null_member_is_shared(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: radix_lexer::Symbol,
) -> bool {
    if super::access::boxed_field_of_object(emitter, object, field).is_some() {
        return false;
    }
    let Some(ty) = object.ty else { return false };
    let ty = emitter.types.nullable_inner(ty).unwrap_or(ty);
    match type_from_id(ty, emitter.types) {
        Type::Struct(owner) => emitter
            .codegen
            .struct_field_info(owner, field)
            .is_some_and(|info| info.shared),
        _ => false,
    }
}

pub(super) fn generate_non_null_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    chain: &HirNonNullKind,
) -> Result<(), CodegenError> {
    // A panic/return guard can rebind the path to `&T` while the inner path's
    // HIR type remains `Option<T>`. The enclosing non-null assertion is the
    // proof that lets us consume the rebound payload here.
    if let HirNonNullKind::Member(field) = chain
        && let HirExpressionKind::Path(_) = &object.kind
        // Recursive/boxed fields keep the existing carrier handling below;
        // this fast path is only the plain field access needed for a guarded
        // `result!.data` read.
        && super::access::boxed_field_of_object(emitter, object, *field).is_none()
        && super::write_guard_shadowed_read(emitter.codegen, object, emitter.writer)
    {
        emitter.writer.write(".");
        emitter
            .writer
            .write(&emitter.codegen.rust_field_ident(*field));
        if non_null_member_is_shared(emitter, object, *field) {
            emitter.writer.write(".borrow().clone()");
        }
        return Ok(());
    }
    let object_is_option = expr_type_is_option(object, emitter.types);
    if matches!(chain, HirNonNullKind::Value) {
        return write_non_null_value(emitter, object, object_is_option, false);
    }
    if object_is_option {
        match chain {
            HirNonNullKind::Member(field) => {
                let boxed = super::access::boxed_field_of_object(emitter, object, *field);
                write_boxed_open(emitter, boxed);
                emitter.writer.write(&trap_form::some_open());
                emitter.writer.write("(");
                write_asserted_object(emitter, object)?;
                emitter.writer.write(").as_ref()");
                emitter
                    .writer
                    .write(&trap_form::some_close(TrapKind::Nonnull));
                emitter.writer.write(".");
                emitter
                    .writer
                    .write(&emitter.codegen.rust_field_ident(*field));
                if non_null_member_is_shared(emitter, object, *field) {
                    emitter.writer.write(".borrow().clone()");
                } else {
                    write_boxed_cloned_close(emitter, boxed);
                }
                return Ok(());
            }
            HirNonNullKind::Index(index) => {
                write_bounded_index_open(emitter, object);
                emitter.writer.write(&trap_form::some_open());
                emitter.writer.write("(");
                write_asserted_object(emitter, object)?;
                emitter.writer.write(").as_ref()");
                emitter
                    .writer
                    .write(&trap_form::some_close(TrapKind::Nonnull));
                generate_non_null_index_expr(emitter, object, index)?;
                return Ok(());
            }
            // `Value` returned above; a call asserts after the match.
            HirNonNullKind::Value | HirNonNullKind::Call(_) => {}
        }
    }

    let boxed = match chain {
        HirNonNullKind::Member(field) => {
            super::access::boxed_field_of_object(emitter, object, *field)
        }
        _ => None,
    };
    write_boxed_open(emitter, boxed);
    if let HirNonNullKind::Index(_) = chain {
        write_bounded_index_open(emitter, object);
    }
    if object_is_option {
        emitter.writer.write(&trap_form::some_open());
        emitter.writer.write("(");
        write_asserted_object(emitter, object)?;
        emitter.writer.write(")");
        emitter
            .writer
            .write(&trap_form::some_close(TrapKind::Nonnull));
    } else if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, object) {
        // A narrowed HIR path can still have Option storage. The assertion
        // projects the payload after checking that storage.
        emitter.generate_narrowed_use(object)?;
    } else {
        emitter.expr(object)?;
    }
    match chain {
        // Written above: the bare assertion has no tail.
        HirNonNullKind::Value => {}
        HirNonNullKind::Member(field) => {
            emitter.writer.write(".");
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident(*field));
            if non_null_member_is_shared(emitter, object, *field) {
                emitter.writer.write(".borrow().clone()");
            }
            match boxed {
                Some(crate::recursive_fields::BoxedField::Direct) => emitter.writer.write(")"),
                Some(crate::recursive_fields::BoxedField::Nullable) => {
                    emitter.writer.write(".as_deref().cloned()");
                }
                None => {}
            }
        }
        HirNonNullKind::Index(index) => {
            generate_non_null_index_expr(emitter, object, index)?;
        }
        HirNonNullKind::Call(args) => {
            emitter.writer.write("(");
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    emitter.writer.write(", ");
                }
                emitter.expr(&arg.expr)?;
            }
            emitter.writer.write(")");
        }
    }
    Ok(())
}

/// True when the non-null index `object![i]` reads a bounded `lista<T, magnitudo N>`,
/// which has no `Index` impl and lowers to a checked `get`.
fn non_null_index_is_bounded_get(emitter: &ExprEmitter<'_, '_>, object: &HirExpression) -> bool {
    matches!(
        optional_chain_inner_type(object, emitter.types).map(|ty| type_from_id(ty, emitter.types)),
        Some(Type::BoundedArray { .. })
    )
}

/// Open the `trap::some(` that wraps a bounded non-null index read; its close
/// is written by [`generate_non_null_index_expr`].
fn write_bounded_index_open(emitter: &mut ExprEmitter<'_, '_>, object: &HirExpression) {
    if non_null_index_is_bounded_get(emitter, object) {
        emitter.writer.write(&trap_form::some_open());
    }
}

fn generate_non_null_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    let inner_ty =
        optional_chain_inner_type(object, emitter.types).map(|ty| type_from_id(ty, emitter.types));

    // Bounded `lista<T, magnitudo N>` carriers have no `Index` impl; mirror the plain
    // index path (access.rs) with the checked `get` contract instead.
    if matches!(inner_ty, Some(Type::BoundedArray { .. })) {
        emitter.writer.write(".get(");
        super::access::write_usize_cast(emitter, index)?;
        emitter.writer.write(&format!(
            ").cloned(){}",
            trap_form::some_close(TrapKind::ListIndex)
        ));
        return Ok(());
    }

    if matches!(inner_ty, Some(Type::Map(..))) && emitter.codegen.uses_shared_collection_handles() {
        emitter.writer.write(".borrow()");
    }
    emitter.writer.write("[");
    match inner_ty {
        Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }) => {
            super::access::write_usize_cast(emitter, index)?;
        }
        Some(Type::Map(key_ty, _)) => {
            let text_literal = matches!(
                type_from_id(key_ty, emitter.types),
                Type::Primitive(Primitive::String)
            ) && matches!(
                index.kind,
                HirExpressionKind::Literal(HirLiteral::String(_))
            );
            if !text_literal {
                emitter.writer.write("&");
            }
            emitter.expr(index)?;
        }
        _ => emitter.expr(index)?,
    }
    emitter.writer.write("]");

    if matches!(
        inner_ty,
        Some(
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Map(_, _)
        )
    ) {
        emitter.writer.write(".clone()");
    }

    Ok(())
}

/// D12.2: open the `(*` deref of a direct boxed recursive field load.
fn write_boxed_open(
    emitter: &mut ExprEmitter<'_, '_>,
    boxed: Option<crate::recursive_fields::BoxedField>,
) {
    if boxed == Some(crate::recursive_fields::BoxedField::Direct) {
        emitter.writer.write("(*");
    }
}

/// D12.2: close a cloned member load in the field's unboxed carrier —
/// `).clone()` after [`write_boxed_open`], `.as_deref().cloned()` for
/// nullable storage, plain `.clone()` for an inline field.
fn write_boxed_cloned_close(
    emitter: &mut ExprEmitter<'_, '_>,
    boxed: Option<crate::recursive_fields::BoxedField>,
) {
    emitter.writer.write(match boxed {
        Some(crate::recursive_fields::BoxedField::Direct) => ").clone()",
        Some(crate::recursive_fields::BoxedField::Nullable) => ".as_deref().cloned()",
        None => ".clone()",
    });
}

fn write_boxed_borrowed_open(
    emitter: &mut ExprEmitter<'_, '_>,
    boxed: Option<crate::recursive_fields::BoxedField>,
    value_is_option: bool,
) {
    match boxed {
        Some(crate::recursive_fields::BoxedField::Direct) => emitter.writer.write("&(*"),
        Some(crate::recursive_fields::BoxedField::Nullable) => {}
        None if !value_is_option => emitter.writer.write("&("),
        None => {}
    }
}

fn write_boxed_borrowed_close(
    emitter: &mut ExprEmitter<'_, '_>,
    boxed: Option<crate::recursive_fields::BoxedField>,
    value_is_option: bool,
) {
    emitter.writer.write(match boxed {
        Some(crate::recursive_fields::BoxedField::Direct) => ")",
        Some(crate::recursive_fields::BoxedField::Nullable) => ".as_deref()",
        None if value_is_option => ".as_ref()",
        None => ")",
    });
}
