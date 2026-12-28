//! Argument planning helpers for Rust call emission.
//!
//! Owns `generate_call_args_with_target_types`, `generate_direct_call_args_with_optional_params`,
//! `generate_spread_call_args`, and related borrowing/cloning logic for call
//! argument expressions.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
#![allow(clippy::match_same_arms)]
use super::super::literal::{decimal_target_width, rust_float_literal, write_decimal_carrier};
use super::{
    CodegenError, DefId, ExprEmitter, HirArrayElement, HirCallArg, HirExpression,
    HirExpressionKind, HirLiteral, Primitive, RustCodegen, Symbol, Type, TypeId, TypeTable,
    expr_may_already_produce_option, type_from_id, type_id_is_dynamic_value,
};
use crate::module::{CallableGenerics, ImportedDefaultLiteral};
use crate::types::substitute_bound_type_params;
use handroll::FxHashMap;
use radix_types::{AccessMarker, AppliedArg};

fn write_access_prefix(emitter: &mut ExprEmitter<'_, '_>, marker: Option<AccessMarker>) {
    match marker {
        Some(AccessMarker::Ref) => emitter.writer.write("&"),
        Some(AccessMarker::Mut) => emitter.writer.write("&mut "),
        Some(AccessMarker::Own | AccessMarker::Copy) | None => {}
    }
}

/// A mutable receiver is already a borrow. Lend its referent to a mutable
/// parameter without trying to borrow the receiver binding itself.
fn write_mut_receiver_reborrow(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    marker: Option<AccessMarker>,
) -> Result<bool, CodegenError> {
    if marker == Some(AccessMarker::Mut)
        && emitter.codegen.current_self_receiver() == crate::module::SelfReceiverForm::Mutable
        && matches!(arg.kind, HirExpressionKind::Path(def) if emitter.codegen.self_alias_matches(def))
    {
        super::super::ops::write_alias_place_borrow(emitter, arg, true)?;
        return Ok(true);
    }
    Ok(false)
}

/// U2: emit one argument for a dispatch-typed parameter (`&dyn Trait` /
/// `&mut dyn Trait` slots) as a borrow of the value — no clone, no boxing.
/// Returns `Ok(false)` when the parameter is not a dyn-reference slot and the
/// caller should use the ordinary argument paths.
fn write_dyn_reference_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    param_ty: TypeId,
    param_def: Option<DefId>,
) -> Result<bool, CodegenError> {
    let (marker, payload) = emitter.types.peel_access_marker(param_ty);
    if matches!(marker, Some(AccessMarker::Own | AccessMarker::Copy)) {
        return Ok(false);
    }
    if !crate::heritage::type_renders_as_dyn_trait(
        emitter.codegen,
        &type_from_id(payload, emitter.types),
    ) {
        return Ok(false);
    }
    let mutable_borrow = match marker {
        Some(AccessMarker::Mut) => true,
        None => param_def.is_some_and(|def| emitter.codegen.local_requires_mutable_binding(def)),
        _ => false,
    };
    emitter
        .writer
        .write(if mutable_borrow { "&mut " } else { "&" });
    emitter.expr_unwrapped(arg)?;
    Ok(true)
}

fn write_mut_union_place_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    target_ty: TypeId,
    marker: Option<AccessMarker>,
) -> Result<bool, CodegenError> {
    if marker != Some(AccessMarker::Mut)
        || !matches!(
            arg.kind,
            HirExpressionKind::Path(_)
                | HirExpressionKind::Field(..)
                | HirExpressionKind::Index(..)
        )
    {
        return Ok(false);
    }
    let (_, target_ty) = emitter.types.peel_access_marker(target_ty);
    let Type::Union(members) = type_from_id(target_ty, emitter.types) else {
        return Ok(false);
    };
    if !crate::heritage::union_is_nominal(&members, emitter.types) {
        return Ok(false);
    }
    let Some(arg_ty) = arg.ty else {
        return Ok(false);
    };
    let (_, arg_ty) = emitter.types.peel_access_marker(arg_ty);
    let arg_type = type_from_id(arg_ty, emitter.types);
    let Some(member) = members
        .iter()
        .find(|member| type_from_id(**member, emitter.types) == arg_type)
    else {
        return Ok(false);
    };
    let wrapper = emitter
        .codegen
        .union_wrapper_name_for(&members, emitter.types);
    let variant =
        crate::heritage::union_member_variant_name(emitter.codegen, *member, emitter.types);

    // A temporary wrapper lets dispatch mutate its active member. The guard's
    // destructor restores that member into the concrete caller place at the end
    // of the call statement, including when the callee exits by unwinding.
    emitter.writer.write("&mut *{ struct __MutUnionWriteback<'a, T, U> { target: &'a mut T, value: Option<U>, restore: fn(U) -> T } ");
    emitter.writer.write("impl<T, U> std::ops::Deref for __MutUnionWriteback<'_, T, U> { type Target = U; fn deref(&self) -> &U { self.value.as_ref().unwrap() } } ");
    emitter.writer.write("impl<T, U> std::ops::DerefMut for __MutUnionWriteback<'_, T, U> { fn deref_mut(&mut self) -> &mut U { self.value.as_mut().unwrap() } } ");
    emitter.writer.write("impl<T, U> Drop for __MutUnionWriteback<'_, T, U> { fn drop(&mut self) { if let Some(value) = self.value.take() { *self.target = (self.restore)(value); } } } ");
    emitter.writer.write("let __mut_union_target = &mut ");
    emitter.generate_narrowed_use_mut(arg)?;
    emitter.writer.write("; let __mut_union_initial = (*__mut_union_target).clone(); __MutUnionWriteback { target: __mut_union_target, value: Some(");
    emitter.writer.write(&wrapper);
    if crate::types::type_is_function_value(*member, emitter.types) {
        emitter.writer.write("::");
        emitter.writer.write(&variant);
        emitter
            .writer
            .write("(__mut_union_initial)), restore: |value| match value { ");
    } else {
        emitter
            .writer
            .write("::from(__mut_union_initial)), restore: |value| match value { ");
    }
    emitter.writer.write(&wrapper);
    emitter.writer.write("::");
    emitter.writer.write(&variant);
    emitter.writer.write("(concrete) => concrete, _ => panic!(\"mutable union parameter changed its concrete member\") } } }");
    Ok(true)
}

/// A mutable argument borrowed from a `Cell` capture needs an owned temporary:
/// `Cell::get` cannot lend its value. This guard lends a mutable copy and
/// writes it back when the call's full expression ends, including unwinding.
fn write_shared_cell_mut_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    marker: Option<AccessMarker>,
) -> bool {
    if marker != Some(AccessMarker::Mut) {
        return false;
    }
    let HirExpressionKind::Path(def_id) = arg.kind else {
        return false;
    };
    if emitter.codegen.is_rebound_alias_cell(def_id)
        && emitter.codegen.shared_capture(def_id) == Some(crate::module::SharedCellKind::RefCell)
    {
        emitter.writer.write("&mut ");
        return super::super::write_rebound_alias_mutable_path(emitter, def_id);
    }
    if emitter.codegen.shared_capture(def_id) != Some(crate::module::SharedCellKind::Cell) {
        return false;
    }

    let name = emitter.codegen.resolve_def(def_id);
    emitter.writer.write("&mut *{ struct __MutCellWriteback<'a, T: Copy> { target: &'a std::cell::Cell<T>, value: T } ");
    emitter.writer.write("impl<T: Copy> std::ops::Deref for __MutCellWriteback<'_, T> { type Target = T; fn deref(&self) -> &T { &self.value } } ");
    emitter.writer.write("impl<T: Copy> std::ops::DerefMut for __MutCellWriteback<'_, T> { fn deref_mut(&mut self) -> &mut T { &mut self.value } } ");
    emitter.writer.write("impl<T: Copy> Drop for __MutCellWriteback<'_, T> { fn drop(&mut self) { self.target.set(self.value); } } ");
    emitter.writer.write("__MutCellWriteback { target: ");
    emitter.writer.write(name);
    emitter.writer.write(".as_ref(), value: ");
    emitter.writer.write(name);
    emitter.writer.write(".get() } }");
    true
}

/// A `mut` argument lends the place itself. A field or element read clones
/// the value out, and the callee would mutate the copy, so those places are
/// written as places (the form a mutating method receiver takes).
fn write_mut_place_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    marker: Option<AccessMarker>,
) -> Result<bool, CodegenError> {
    if marker != Some(AccessMarker::Mut)
        || !matches!(
            arg.kind,
            HirExpressionKind::Field(..) | HirExpressionKind::Index(..)
        )
    {
        return Ok(false);
    }
    emitter.generate_narrowed_use_mut(arg)?;
    Ok(true)
}

/// Select a bounded place before taking the borrow. Borrowing an ordinary
/// indexed read or ternary result would instead clone or move its payload.
fn write_bounded_ref_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    target_ty: TypeId,
    marker: Option<AccessMarker>,
) -> Result<bool, CodegenError> {
    if marker != Some(AccessMarker::Ref)
        || !emitter.types.is_bounded_buffer(target_ty)
        || !matches!(
            arg.kind,
            HirExpressionKind::Field(..)
                | HirExpressionKind::Index(..)
                | HirExpressionKind::If { .. }
                | HirExpressionKind::Call(..)
                | HirExpressionKind::MethodCall(..)
        )
        || !arg.ty.is_some_and(|ty| {
            let source = emitter.types.peel_access_marker(ty).1;
            let target = emitter.types.peel_access_marker(target_ty).1;
            // Semantic checking already proved the list shape. A generic
            // capacity or the b8 specialization may spell a different type ID,
            // but both sides of a fixed-list view use the same slice carrier.
            let is_fixed_list = |id| {
                matches!(
                    emitter.types.get(id),
                    Type::BoundedArray { .. } | Type::BoundedBytes { .. }
                )
            };
            emitter.types.equals(source, target) || is_fixed_list(source) && is_fixed_list(target)
        })
        || emitter.expr_overrides.iter().any(|(id, _)| *id == arg.id)
        || !crate::stmt::bounded_conditional_sources(emitter.codegen, arg, emitter.types)
    {
        return Ok(false);
    }
    crate::stmt::write_bounded_borrow(emitter, arg)?;
    Ok(true)
}

/// A `ref` argument that is a field chain off a binding (`w.prey`) lends the
/// place itself. Reading the field would clone the whole value, only to
/// borrow the copy.
fn write_ref_field_place_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    payload_ty: TypeId,
    marker: Option<AccessMarker>,
    shared_collection_carrier: bool,
) -> Result<bool, CodegenError> {
    fn field_chain_off_path(expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(_) => true,
            HirExpressionKind::Field(object, _) => field_chain_off_path(object),
            _ => false,
        }
    }
    if marker != Some(AccessMarker::Ref)
        || !matches!(arg.kind, HirExpressionKind::Field(..))
        || !field_chain_off_path(arg)
        || matches!(
            type_from_id(payload_ty, emitter.types),
            Type::Option(_) | Type::Func(_)
        )
    {
        return Ok(false);
    }
    if shared_collection_carrier {
        // A same-module shared collection parameter lends the Rc carrier, not
        // the HashMap/HashSet behind a temporary RefCell borrow.
        super::super::generate_postfix_receiver(emitter, arg)?;
    } else {
        emitter.generate_narrowed_use(arg)?;
    }
    Ok(true)
}

fn arg_conflicts_with_later_mut_arg(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    arg: &HirExpression,
    later_args: &[HirCallArg],
    later_params: &[super::super::super::FunctionParamInfo<'_>],
) -> bool {
    let Some(root) = super::receiver_place_root(codegen, arg) else {
        return false;
    };
    if codegen.imported_namespace_module(root).is_some() {
        return false;
    }
    later_args.iter().enumerate().any(|(offset, later)| {
        let direct_mut = matches!(later.marker, Some(radix_hir::HirArgMarker::Mut))
            || later_params.get(offset).is_some_and(|param| {
                types.peel_access_marker(param.ty).0 == Some(AccessMarker::Mut)
            });
        if direct_mut && super::receiver_place_root(codegen, &later.expr) == Some(root) {
            return true;
        }
        super::index_conflicts_with_receiver_root(codegen, types, arg, &later.expr)
    })
}

/// A `ref` (or inferred-borrow) argument naming a `LazyLock` module-constant
/// set borrows the static without cloning its `HashSet`:
/// - in standard mode, lends `*__faber_const_<name>` directly after `&`;
/// - under shared collection handles, clones the O(1) `Rc` handle out of the
///   thread-local `LazyCell` (`__faber_const_<name>__SHARED`) so each read-only
///   call avoids cloning the `HashSet` or allocating a fresh `Rc::new(...)`.
fn write_ref_lazy_const_set_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    marker: Option<AccessMarker>,
) -> bool {
    if marker != Some(AccessMarker::Ref) {
        return false;
    }
    let Some(def_id) = super::super::lazy_const_set_def(emitter.codegen, emitter.types, arg) else {
        return false;
    };
    if emitter.codegen.uses_shared_collection_handles() {
        emitter.writer.write("__faber_const_");
        emitter.writer.write(emitter.codegen.resolve_def(def_id));
        emitter
            .writer
            .write("__SHARED.with(|__s| std::rc::Rc::clone(&**__s))");
    } else {
        emitter.writer.write("*__faber_const_");
        emitter.writer.write(emitter.codegen.resolve_def(def_id));
    }
    true
}

fn access_marker_at(types: &TypeTable, ty: TypeId) -> Option<AccessMarker> {
    types.peel_access_marker(ty).0
}

pub(in crate::expr) fn generate_call_args_with_target_types_and_modes(
    emitter: &mut ExprEmitter<'_, '_>,
    target_tys: &[TypeId],
    _modes: &[radix_types::SemanticParamMode],
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            emitter.writer.write(", ");
        }
        let target_ty = target_tys.get(i).copied();
        let marker = target_ty.and_then(|ty| access_marker_at(emitter.types, ty));
        if let Some(ty) = target_ty
            && marker == Some(AccessMarker::Copy)
            && write_class_copy_arg(
                emitter,
                &arg.expr,
                call_arg_payload_type(emitter.types, ty),
                false,
            )?
        {
            continue;
        }
        if let Some(ty) = target_ty
            && write_dyn_reference_arg(emitter, &arg.expr, ty, None)?
        {
            continue;
        }
        if let Some(ty) = target_ty
            && write_mut_union_place_arg(emitter, &arg.expr, ty, marker)?
        {
            continue;
        }
        if write_shared_cell_mut_arg(emitter, &arg.expr, marker) {
            continue;
        }
        if marker == Some(AccessMarker::Mut)
            && matches!(arg.expr.kind, HirExpressionKind::Index(..))
            && write_mut_place_arg(emitter, &arg.expr, marker)?
        {
            continue;
        }
        if let Some(ty) = target_ty
            && write_bounded_ref_arg(emitter, &arg.expr, ty, marker)?
        {
            continue;
        }
        if write_mut_receiver_reborrow(emitter, &arg.expr, marker)? {
            continue;
        }
        write_access_prefix(emitter, marker);
        if write_mut_place_arg(emitter, &arg.expr, marker)? {
            continue;
        }
        if write_ref_lazy_const_set_arg(emitter, &arg.expr, marker) {
            continue;
        }
        generate_call_arg_expr(
            emitter,
            &arg.expr,
            target_ty.map(|ty| call_arg_payload_type(emitter.types, ty)),
            marker == Some(AccessMarker::Copy) || marker.is_none(),
        )?;
    }
    Ok(())
}

pub(super) fn call_arg_target_types(
    callee: &HirExpression,
    types: &TypeTable,
) -> Option<Vec<TypeId>> {
    match callee.ty.map(|ty| type_from_id(ty, types)) {
        Some(Type::Func(sig)) => Some(sig.params.iter().map(|param| param.ty).collect()),
        _ => None,
    }
}

pub(super) fn call_arg_param_modes(
    callee: &HirExpression,
    types: &TypeTable,
) -> Option<Vec<radix_types::SemanticParamMode>> {
    match callee.ty.map(|ty| type_from_id(ty, types)) {
        Some(Type::Func(sig)) => Some(sig.params.iter().map(|param| param.mode).collect()),
        _ => None,
    }
}

/// The call site writes the access prefix itself, so target typing must use
/// the marked type's carrier payload or a string literal would remain `&str`
/// when the callee expects `String` (and `&String` would receive `&&str`).
fn call_arg_payload_type(types: &TypeTable, ty: TypeId) -> TypeId {
    let (marker, payload) = types.peel_access_marker(ty);
    marker.map_or(ty, |_| payload)
}

/// The type arguments a receiver's type carries (`Deque<int>` carries `int`).
fn receiver_type_args(types: &TypeTable, receiver_ty: TypeId) -> Vec<AppliedArg> {
    let (_, mut ty) = types.peel_access_marker(receiver_ty);
    loop {
        match type_from_id(ty, types) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = inner,
            Type::Applied(_, args) => return args,
            _ => return Vec::new(),
        }
    }
}

/// Bind one call's declared generics: the genus's parameters by the receiver's
/// type arguments, the callable's own by the call's explicit type arguments.
/// A parameter with no argument stays unbound and keeps its generic type.
fn call_bindings(
    types: &TypeTable,
    generics: &CallableGenerics,
    type_args: &[TypeId],
    receiver_ty: Option<TypeId>,
) -> FxHashMap<Symbol, TypeId> {
    let mut bindings = FxHashMap::default();
    if let Some(receiver_ty) = receiver_ty {
        for (name, arg) in generics
            .genus
            .iter()
            .zip(receiver_type_args(types, receiver_ty))
        {
            if let AppliedArg::Type(ty) = arg {
                bindings.insert(*name, ty);
            }
        }
    }
    for (name, ty) in generics.own.iter().zip(type_args) {
        bindings.insert(*name, *ty);
    }
    bindings
}

fn param_ty_at_call_site(
    types: &TypeTable,
    bindings: &FxHashMap<Symbol, TypeId>,
    param_ty: TypeId,
) -> TypeId {
    substitute_bound_type_params(types, bindings, param_ty)
}

fn write_class_copy_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    target: TypeId,
    optional_slot: bool,
) -> Result<bool, CodegenError> {
    if matches!(arg.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
        return Ok(false);
    }
    let inner = crate::type_shape::optional_value_type(target, emitter.types);
    let optional = expr_may_already_produce_option(emitter.codegen, arg, emitter.types);
    let lift = (optional_slot || inner.is_some()) && !optional;
    let copy_ty = if lift {
        inner.unwrap_or(target)
    } else {
        arg.ty.unwrap_or(target)
    };
    let Some(suffix) =
        crate::class_state::copy_suffix(emitter.codegen, copy_ty, optional, emitter.types)
    else {
        return Ok(false);
    };
    emitter.writer.write(if lift { "Some((" } else { "(" });
    emitter.expr_as_type(arg, copy_ty)?;
    emitter.writer.write(")");
    emitter.writer.write(&suffix);
    if lift {
        emitter.writer.write(")");
    }
    Ok(true)
}

fn generate_optional_call_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    value_ty: TypeId,
) -> Result<(), CodegenError> {
    let marker = access_marker_at(emitter.types, value_ty);
    let payload_ty = call_arg_payload_type(emitter.types, value_ty);
    match marker {
        Some(AccessMarker::Ref) => {
            emitter.writer.write("Some(");
            if !write_bounded_ref_arg(emitter, arg, value_ty, marker)? {
                emitter.writer.write("&");
                if !write_ref_lazy_const_set_arg(emitter, arg, marker) {
                    generate_call_arg_expr(emitter, arg, Some(payload_ty), false)?;
                }
            }
            emitter.writer.write(")");
        }
        Some(AccessMarker::Mut) => {
            emitter.writer.write("Some(");
            if !write_shared_cell_mut_arg(emitter, arg, marker) {
                write_access_prefix(emitter, marker);
                generate_call_arg_expr(emitter, arg, Some(payload_ty), false)?;
            }
            emitter.writer.write(")");
        }
        Some(AccessMarker::Copy) => {
            if expr_may_already_produce_option(emitter.codegen, arg, emitter.types) {
                emitter.expr_unwrapped(arg)?;
                emitter.writer.write(".clone()");
            } else {
                emitter.writer.write("Some(");
                generate_call_arg_expr(emitter, arg, Some(payload_ty), false)?;
                emitter.writer.write(".clone())");
            }
        }
        Some(AccessMarker::Own) | None => {
            emitter.expr_as_optional_target(arg, payload_ty)?;
        }
    }
    Ok(())
}

fn generate_inferred_optional_borrow_arg(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    inner_ty: TypeId,
) -> Result<(), CodegenError> {
    if !expr_may_already_produce_option(emitter.codegen, arg, emitter.types) {
        emitter.writer.write("Some(&");
        if !write_ref_lazy_const_set_arg(emitter, arg, Some(AccessMarker::Ref)) {
            generate_call_arg_expr(emitter, arg, Some(inner_ty), false)?;
        }
        emitter.writer.write(")");
        return Ok(());
    }

    if let HirExpressionKind::Field(object, field) = &arg.kind
        && matches!(
            super::super::access::boxed_field_of_object(emitter, object, *field),
            Some(crate::recursive_fields::BoxedField::Nullable)
        )
    {
        return emitter.generate_narrowed_use(arg);
    }
    if super::super::option::generate_borrowed_optional_member_expr(emitter, arg)? {
        return Ok(());
    }
    if let HirExpressionKind::Path(def_id) = &arg.kind
        && emitter.codegen.binding_type(*def_id).is_some_and(|ty| {
            emitter.codegen.param_is_inferred_borrow(*def_id, ty)
                || crate::type_shape::optional_ref_value_type(ty, emitter.types).is_some()
        })
    {
        return emitter.expr_unwrapped(arg);
    }
    emitter.generate_narrowed_use(arg)?;
    emitter.writer.write(".as_ref()");
    Ok(())
}

/// Emit the arguments of a call to a callable whose parameter metadata is
/// known. `receiver_ty` is the type of the method receiver, when there is one:
/// its type arguments bind the genus parameters the signature names.
///
/// `result_ty` is the call's own result type: a callee that takes a result
/// shape (see `crate::return_shape`) gets it as a trailing argument.
pub(in crate::expr) fn generate_direct_call_args_with_optional_params(
    emitter: &mut ExprEmitter<'_, '_>,
    type_args: &[TypeId],
    receiver_ty: Option<TypeId>,
    params: &[super::super::super::FunctionParamInfo<'_>],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let bindings = params.first().map_or_else(FxHashMap::default, |param| {
        call_bindings(emitter.types, &param.generics, type_args, receiver_ty)
    });
    for (idx, param) in params.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }

        let param_ty = param_ty_at_call_site(emitter.types, &bindings, param.ty);

        let declared_marker = access_marker_at(emitter.types, param_ty);
        // A read-only unmarked parameter is lent, not copied (`param_borrow`).
        let inferred_borrow = declared_marker.is_none()
            && param.inferred_borrow.unwrap_or_else(|| {
                emitter
                    .codegen
                    .param_is_inferred_borrow(param.def_id, param.ty)
            });
        let marker = if inferred_borrow {
            Some(AccessMarker::Ref)
        } else {
            declared_marker
        };
        let inferred_optional_ty = inferred_borrow
            .then(|| crate::type_shape::optional_value_type(param_ty, emitter.types))
            .flatten();
        if let Some(arg) = args.get(idx) {
            // A promise-typed slot stores the promise itself, not its resolved
            // payload, so an async call argument keeps its `.await` off here and
            // the callee (or the storing site) resolves it.
            let previous_policy = emitter.policy;
            let arg_ty = call_arg_payload_type(emitter.types, param_ty);
            // Set, not inherit: the flag describes this argument's own slot, so
            // a non-promise argument inside a promise-typed one still awaits.
            emitter.policy = emitter
                .policy
                .with_promise_value(crate::type_shape::type_id_is_promise(arg_ty, emitter.types));
            let optional_slot = param.optional
                && !param.default_uncarried
                && param.default.is_none()
                && param.default_literal.is_none();
            if declared_marker == Some(AccessMarker::Copy)
                && write_class_copy_arg(emitter, &arg.expr, arg_ty, optional_slot)?
            {
                // Detach class state only at the explicit copy boundary.
            } else if let Some(inner_ty) = inferred_optional_ty {
                generate_inferred_optional_borrow_arg(emitter, &arg.expr, inner_ty)?;
            } else if optional_slot {
                generate_optional_call_arg(emitter, &arg.expr, param_ty)?;
            } else if marker == Some(AccessMarker::Ref)
                && matches!(arg.expr.kind, HirExpressionKind::Index(..))
                && matches!(type_from_id(arg_ty, emitter.types), Type::Struct(_))
                && !indexed_argument_overlaps_mutation(emitter.codegen, &arg.expr, args)
                && !emitter
                    .expr_overrides
                    .iter()
                    .any(|(id, _)| *id == arg.expr.id)
                && !args[idx + 1..].iter().any(|later| {
                    super::index_conflicts_with_receiver_root(
                        emitter.codegen,
                        emitter.types,
                        &arg.expr,
                        &later.expr,
                    )
                })
                && super::super::access::write_indexed_list_element_borrow(emitter, &arg.expr)?
            {
                // The checked list projection already returns a reference.
            } else if write_bounded_ref_arg(emitter, &arg.expr, param_ty, marker)? {
                // The selected place or returned borrow already supplies `&T`.
            } else if write_dyn_reference_arg(emitter, &arg.expr, param_ty, Some(param.def_id))? {
                // Dispatch-typed param (U2): the argument borrows into
                // `&dyn Trait` / `&mut dyn Trait`; coercion happens at the
                // call site (unsize from concrete, deref from `Box<dyn>`).
            } else if write_mut_receiver_reborrow(emitter, &arg.expr, marker)? {
                // The receiver binding is already a mutable reference.
            } else if write_mut_union_place_arg(emitter, &arg.expr, param_ty, marker)? {
                // A concrete place is wrapped temporarily; its active member
                // is written back when the call's guard is dropped.
            } else if write_shared_cell_mut_arg(emitter, &arg.expr, marker) {
                // A `Cell` capture is lent through a write-back guard.
            } else if marker == Some(AccessMarker::Mut)
                && matches!(arg.expr.kind, HirExpressionKind::Index(..))
                && write_mut_place_arg(emitter, &arg.expr, marker)?
            {
                // An indexed `get_mut` projection already yields `&mut T`.
            } else {
                write_access_prefix(emitter, marker);
                let call_arg_ty = call_arg_payload_type(emitter.types, param_ty);
                let shared_collection_carrier = param.inferred_borrow.is_none()
                    && emitter.codegen.uses_shared_collection_handles()
                    && crate::type_shape::type_id_is_shared_collection(call_arg_ty, emitter.types);
                if let Some(store) =
                    super::super::exact_int::witness_argument_store(emitter, &arg.expr)
                    && emitter.peeled_witness_args.contains(&arg.expr.id)
                {
                    // A staged call argument keeps only its raw exact value in the
                    // tuple; the checked store runs after the call's size checks.
                    super::super::exact_int::write_exact(emitter, store.source, false)?;
                } else if write_mut_place_arg(emitter, &arg.expr, marker)? {
                    // Lent as the place itself, never as a clone.
                } else if write_ref_field_place_arg(
                    emitter,
                    &arg.expr,
                    call_arg_ty,
                    marker,
                    shared_collection_carrier,
                )? {
                    // A shared borrow of a field chain lends the field itself.
                    // A later argument may invoke a mutable method on the
                    // owner. Snapshot only this argument before that call.
                    if marker == Some(AccessMarker::Ref)
                        && arg_conflicts_with_later_mut_arg(
                            emitter.codegen,
                            emitter.types,
                            &arg.expr,
                            &args[idx + 1..],
                            &params[idx + 1..],
                        )
                    {
                        emitter.writer.write(".clone()");
                    }
                } else if write_ref_lazy_const_set_arg(emitter, &arg.expr, marker) {
                    // A shared borrow of a LazyLock set lends `*__faber_const_...` directly.
                } else if !generate_borrowed_array_literal(emitter, &arg.expr, call_arg_ty, marker)?
                {
                    let adapted = !matches!(marker, Some(AccessMarker::Ref | AccessMarker::Mut))
                        && generate_bounded_byte_generic_argument(
                            emitter,
                            &arg.expr,
                            call_arg_ty,
                            marker == Some(AccessMarker::Copy) || marker.is_none(),
                        )?;
                    if !adapted {
                        generate_call_arg_expr(
                            emitter,
                            &arg.expr,
                            Some(call_arg_ty),
                            marker == Some(AccessMarker::Copy) || marker.is_none(),
                        )?;
                        if marker == Some(AccessMarker::Ref)
                            && !shared_collection_carrier
                            && arg_conflicts_with_later_mut_arg(
                                emitter.codegen,
                                emitter.types,
                                &arg.expr,
                                &args[idx + 1..],
                                &params[idx + 1..],
                            )
                        {
                            emitter.writer.write(".clone()");
                        }
                    }
                }
            }
            emitter.policy = previous_policy;
        } else if let Some(default) = param.default {
            write_access_prefix(emitter, marker);
            emitter.expr(default)?;
        } else if let Some(literal) = &param.default_literal {
            write_access_prefix(emitter, marker);
            let payload_ty = call_arg_payload_type(emitter.types, param_ty);
            write_imported_default_for_slot(emitter, literal, payload_ty)?;
        } else if param.default_uncarried {
            // An imported `vel` default that is not a carryable literal: the
            // callee slot is a plain `T`, so `None` would be a type error (or
            // worse, silently wrong). Fail closed by name rather than emit a
            // default the importer cannot reproduce.
            return Err(CodegenError::not_yet("an imported `vel` default is not a literal the Rust importer can carry; pass the argument explicitly"
                    .to_owned(), vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_imported_default_unsupported",
                )]));
        } else if param.optional {
            emitter.writer.write("None");
        }
    }
    if crate::return_shape::callee_takes_return_shape(params, emitter.types) {
        emitter.writer.write(", ");
        super::return_shape_arg::write_return_shape_arg(
            emitter,
            result_ty,
            args.first().map(|arg| &arg.expr),
        )?;
    }
    Ok(())
}

pub(super) fn direct_spread_call_arity(
    codegen: &RustCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
) -> Option<usize> {
    if args.len() != 1 || !args[0].spread {
        return None;
    }
    let HirExpressionKind::Path(def_id) = callee.kind else {
        return None;
    };
    codegen
        .function_param_count(def_id)
        .filter(|count| *count > 1)
}

pub(super) fn generate_spread_call_args(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    arity: usize,
) -> Result<(), CodegenError> {
    for index in 0..arity {
        if index > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write("(");
        emitter.expr_unwrapped(arg)?;
        emitter.writer.write(&format!("[{index}usize].clone()"));
        emitter.writer.write(")");
    }
    Ok(())
}

/// Emit one imported `vel` default for the callee's payload slot.
///
/// A default-carrying parameter whose declared type is nullable (`T ∪ nihil`,
/// `Option<T>`) stores `Option<T>` in Rust, so the omitted argument must be
/// wrapped in `Some(..)` — a bare literal is a type error there. A `Nihil`
/// default already is the wrapped shape and stays a bare `None`, and a plain
/// `T` slot keeps the unwrapped literal. The option decision lives here at
/// the call site; [`write_imported_default_literal`] stays shape-blind.
fn write_imported_default_for_slot(
    emitter: &mut ExprEmitter<'_, '_>,
    literal: &ImportedDefaultLiteral,
    slot_ty: TypeId,
) -> Result<(), CodegenError> {
    match crate::type_shape::optional_value_type(slot_ty, emitter.types) {
        Some(inner_ty) if !matches!(literal, ImportedDefaultLiteral::None) => {
            emitter.writer.write("Some(");
            write_imported_default_literal(emitter, literal, inner_ty)?;
            emitter.writer.write(")");
        }
        _ => write_imported_default_literal(emitter, literal, slot_ty)?,
    }
    Ok(())
}

/// Emit an owned imported `vel` default at the call site.
///
/// The literal was decoded with the sibling interner when the metadata was
/// built, so emission never resolves a sibling symbol through the importer's
/// interner.
///
/// `ty` is the callee parameter's payload type (access marker peeled); it picks
/// the `f32::` / `f64::` constant family for non-finite floats, as local
/// literal emission does.
fn write_imported_default_literal(
    emitter: &mut ExprEmitter<'_, '_>,
    literal: &ImportedDefaultLiteral,
    ty: TypeId,
) -> Result<(), CodegenError> {
    match literal {
        ImportedDefaultLiteral::Int(value) => {
            // An `inf` slot stores `faber::Magnus`, so a bare integer is an
            // E0308 at the generated call site; reuse the local literal path
            // so the imported default is byte-identical to local emission.
            if crate::expr::big_integer_int::is_inf_type(emitter.types, ty) {
                crate::expr::big_integer_int::write_inf_literal(
                    &HirLiteral::Int(*value),
                    emitter.writer,
                )?;
            } else if *value > i64::MAX as u64 {
                // Match `generate_literal_with_type`: an upper-half `u64`
                // magnitude only fits an explicit suffix; smaller values infer
                // from the callee slot.
                emitter.writer.write(&format!("{value}u64"));
            } else {
                emitter.writer.write(&value.to_string());
            }
        }
        ImportedDefaultLiteral::NegativeInt(value) => {
            if crate::expr::big_integer_int::is_inf_type(emitter.types, ty) {
                // The decode side rejects magnitudes below `i64::MIN`, so
                // `-<magnitude>_i64` is always a valid Rust literal.
                emitter
                    .writer
                    .write(&format!("faber::Magnus::from_i64(-{value}_i64)"));
            } else {
                // The decode side rejects magnitudes below `i64::MIN`, so the
                // prefixed literal always fits the signed callee slot.
                emitter.writer.write("-");
                emitter.writer.write(&value.to_string());
            }
        }
        // A text-carrying decimal default must reproduce the same scaled
        // integer carrier as the sibling unit's local literal for a decimal
        // target width; only when the slot is a plain float does the float
        // path apply (the text is then irrelevant).
        ImportedDefaultLiteral::FloatText { value, text } => {
            if let Some(width) = decimal_target_width(Some(ty), Some(emitter.types)) {
                write_decimal_carrier(text, width, emitter.writer)?;
            } else {
                let rendered = rust_float_literal(*value, Some(ty), Some(emitter.types));
                emitter.writer.write(&rendered);
            }
        }
        ImportedDefaultLiteral::NegativeFloatText { value, text } => {
            if let Some(width) = decimal_target_width(Some(ty), Some(emitter.types)) {
                write_decimal_carrier(&format!("-{text}"), width, emitter.writer)?;
            } else {
                let rendered = rust_float_literal(*value, Some(ty), Some(emitter.types));
                emitter.writer.write("-");
                emitter.writer.write(&rendered);
            }
        }
        // No source text to scale: the plain float arms keep the float
        // path unconditionally, byte-identical to the historical spelling.
        ImportedDefaultLiteral::Float(value) => {
            let rendered = rust_float_literal(*value, Some(ty), Some(emitter.types));
            emitter.writer.write(&rendered);
        }
        ImportedDefaultLiteral::NegativeFloat(value) => {
            let rendered = rust_float_literal(*value, Some(ty), Some(emitter.types));
            emitter.writer.write("-");
            emitter.writer.write(&rendered);
        }
        ImportedDefaultLiteral::Text(value) => {
            super::super::literal::write_rust_string_literal(value, emitter.writer);
            emitter.writer.write(".to_string()");
        }
        ImportedDefaultLiteral::Character(value) => {
            emitter.writer.write(&format!("{value:?}"));
        }
        ImportedDefaultLiteral::Boolean(value) => {
            emitter.writer.write(if *value { "true" } else { "false" });
        }
        ImportedDefaultLiteral::None => emitter.writer.write("None"),
    }
    Ok(())
}

fn generate_bounded_byte_generic_argument(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    target_ty: TypeId,
    clone_owned_path: bool,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = arg.ty else {
        return Ok(false);
    };
    let Type::BoundedBytes { capacity } = type_from_id(source_ty, emitter.types) else {
        return Ok(false);
    };
    let Type::BoundedArray { element, .. } = type_from_id(target_ty, emitter.types) else {
        return Ok(false);
    };
    if !matches!(
        type_from_id(element, emitter.types),
        Type::Bits(radix_types::BitsWidth::B8) | Type::Param(_)
    ) {
        return Ok(false);
    }
    let capacity =
        crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
    let element = "u8";
    let clone = match crate::expr::planned_clone_at(emitter.codegen, arg.id)? {
        Some(planned) => planned && clone_owned_path,
        None => clone_owned_path && call_arg_clones_owned_path(emitter.codegen, arg, emitter.types),
    };

    // Generic Rust functions preserve `list<T, N>` as `ListaN<T, N>`. The
    // concrete Faber `list<b8, N>` uses the byte-specialized `OctetiN<N>`
    // carrier, so adapt the live byte prefix at this call boundary.
    emitter.writer.write("faber::trap::ok(faber::ListaN::<");
    emitter.writer.write(element);
    emitter.writer.write(", ");
    emitter.writer.write(&capacity);
    emitter.writer.write(">::try_from_vec((");
    emitter.expr_unwrapped(arg)?;
    if clone {
        emitter.writer.write(".clone()");
    }
    emitter
        .writer
        .write(").as_bytes().to_vec()), faber::Trap::Capacity)");
    Ok(true)
}

pub(super) fn generate_call_arg_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    target_ty: Option<TypeId>,
    clone_owned_path: bool,
) -> Result<(), CodegenError> {
    // Function values are `Rc<dyn Fn>` in every position (operator ruling
    // 2026-09-24): a closure literal argument is already an `Rc`, and a
    // function-value path clones its `Rc` at the use site. No reborrow.
    //
    // SCR-07: a decided plan row is authoritative for duplicate-then-own at
    // this argument use site; the carrier-shape query remains only as the
    // unplanned fallback.
    let clones_owned_path = !emitter.codegen.movable_loop_args.borrow().contains(&arg.id)
        && match crate::expr::planned_clone_at(emitter.codegen, arg.id)? {
            Some(planned) => planned && clone_owned_path,
            None => {
                clone_owned_path && call_arg_clones_owned_path(emitter.codegen, arg, emitter.types)
            }
        };
    if clones_owned_path
        && target_ty
            .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::BoundedArray { .. }))
        && crate::expr::write_fixed_list_view_copy(emitter, arg)?
    {
        return Ok(());
    }
    if let Some(target_ty) = target_ty {
        // CG2-R06 seam-2: a nullable-TYPE param (`T ∪ nihil`, non-`sponte`)
        // stores `Option<T>` in Rust, so the call site must pass an `Option`.
        // A plain value is wrapped in `Some(...)` — the caller's access
        // prefix stays outside, so `&4` becomes `&Some(4)` (a bare `&4` is E0308
        // against `&Option<i64>`). A call arg that already produces an Option
        // value flows through unwrapped. Mirrors the `sponte`-param wrap in
        // `generate_optional_call_arg`.
        if let Type::Option(inner) = type_from_id(target_ty, emitter.types) {
            if let HirExpressionKind::Path(def_id) = &arg.kind
                && emitter.codegen.binding_type(*def_id).is_some_and(|ty| {
                    emitter.codegen.param_is_inferred_borrow(*def_id, ty)
                        && crate::type_shape::optional_value_type(ty, emitter.types).is_some()
                })
            {
                emitter.expr_unwrapped(arg)?;
                // Cloning Option<&T> clones only the reference. An owned
                // nullable slot needs the payload cloned out of the borrow.
                emitter.writer.write(".as_deref().cloned()");
            } else if expr_may_already_produce_option(emitter.codegen, arg, emitter.types) {
                emitter.expr_unwrapped(arg)?;
                if clones_owned_path {
                    emitter.writer.write(".clone()");
                }
            } else {
                // M1: the owned binding is cloned INSIDE the Some wrap —
                // `Some(x.clone())`, never `Some(x).clone()`. The old shape
                // moved `x` into the Option temporary before `.clone()` ran,
                // so a second use of the same binding in one call was a
                // use-after-move (Rust E0382).
                emitter.writer.write("Some(");
                emitter.expr_as_type(arg, inner)?;
                if clones_owned_path {
                    emitter.writer.write(crate::expr::owned_clone_suffix(
                        emitter.codegen,
                        arg,
                        emitter.types,
                    ));
                }
                emitter.writer.write(")");
            }
            return Ok(());
        }
        // A generic parameter gives rustc nothing to infer an integer
        // literal from, so it would default to `i32` and the callee would see
        // a different type than the one Faber typed (`h(1)` is an `int`).
        // Spell the literal at its Faber width.
        if matches!(type_from_id(target_ty, emitter.types), Type::Param(_))
            && let HirExpressionKind::Literal(HirLiteral::String(_)) = &arg.kind
            && let Some(arg_ty) = arg.ty
            && matches!(
                type_from_id(arg_ty, emitter.types),
                Type::Primitive(Primitive::String)
            )
        {
            // Faber text literals are owned values. Leave the Rust generic
            // argument owned too, rather than letting inference choose `&str`.
            emitter.expr_as_type(arg, arg_ty)?;
            return Ok(());
        }
        if matches!(type_from_id(target_ty, emitter.types), Type::Param(_))
            && let HirExpressionKind::Literal(HirLiteral::Int(n)) = &arg.kind
            && let Some(arg_ty) = arg.ty
            && matches!(
                type_from_id(arg_ty, emitter.types),
                Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
            )
        {
            let rust_ty = crate::types::type_to_rust(emitter.codegen, arg_ty, emitter.types);
            emitter.writer.write(&format!("{n}_{rust_ty}"));
            return Ok(());
        }
        if type_id_is_dynamic_value(target_ty, emitter.types) && clones_owned_path {
            emitter.writer.write("faber::Valor::from(");
            if !super::super::value_conversion::write_bounded_text_for_value(emitter, arg)? {
                emitter.expr_unwrapped(arg)?;
                emitter.writer.write(crate::expr::owned_clone_suffix(
                    emitter.codegen,
                    arg,
                    emitter.types,
                ));
            }
            emitter.writer.write(")");
            return Ok(());
        }
        if clones_owned_path
            && crate::expr::try_write_nominal_union_value_clone(emitter, arg, target_ty)?
        {
            return Ok(());
        }
        emitter.expr_as_type(arg, target_ty)?;
    } else {
        emitter.expr_unwrapped(arg)?;
    }
    if clones_owned_path {
        emitter.writer.write(crate::expr::owned_clone_suffix(
            emitter.codegen,
            arg,
            emitter.types,
        ));
    }
    Ok(())
}

pub(super) fn generate_untyped_call_args_with_inferred_borrows(
    emitter: &mut ExprEmitter<'_, '_>,
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        // SCR-07: a decided plan row is authoritative for the borrow carrier;
        // the inferred-borrow heuristic remains only as the unplanned fallback.
        let (borrowed, shared_ref) =
            match crate::expr::planned_borrow_prefix_at(emitter.codegen, arg.expr.id)? {
                crate::expr::PlannedBorrowPrefix::Borrow(prefix) => {
                    emitter.writer.write(prefix);
                    (true, prefix == "&")
                }
                crate::expr::PlannedBorrowPrefix::Owned => (false, false),
                crate::expr::PlannedBorrowPrefix::Unplanned => {
                    let borrowed = untyped_arg_needs_inferred_borrow(emitter, &arg.expr);
                    if borrowed {
                        emitter.writer.write("&");
                    }
                    (borrowed, borrowed)
                }
            };
        if shared_ref && write_ref_lazy_const_set_arg(emitter, &arg.expr, Some(AccessMarker::Ref)) {
            continue;
        }
        generate_call_arg_expr(emitter, &arg.expr, arg.expr.ty, !borrowed)?;
    }
    Ok(())
}

fn untyped_arg_needs_inferred_borrow(emitter: &ExprEmitter<'_, '_>, arg: &HirExpression) -> bool {
    match &arg.kind {
        HirExpressionKind::Path(def_id) => {
            if emitter.codegen.binding_is_borrowed_param(*def_id) {
                return true;
            }
            // Function-typed bindings pass their `Rc` by value (the path
            // emission clones it); never an inferred borrow.
            if call_arg_is_function_typed_binding(emitter, arg) {
                return false;
            }
            emitter
                .codegen
                .binding_type(*def_id)
                .or(arg.ty)
                .is_some_and(|ty| !type_is_trivially_copy_call_arg(ty, emitter.types))
        }
        HirExpressionKind::Field(_, _) => arg
            .ty
            .is_some_and(|ty| !type_is_trivially_copy_call_arg(ty, emitter.types)),
        _ => false,
    }
}

fn type_is_trivially_copy_call_arg(type_id: TypeId, types: &TypeTable) -> bool {
    match type_from_id(type_id, types) {
        Type::Primitive(
            Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Bool
            | Primitive::None
            | Primitive::Void,
        ) => true,
        // The unbounded `inf` is a heap bignum: cloned, never copied.
        Type::SizedNumeric(_, width) => !width.is_unbounded(),
        Type::Alias(_, resolved) => type_is_trivially_copy_call_arg(resolved, types),
        Type::Option(inner) => type_is_trivially_copy_call_arg(inner, types),
        _ => false,
    }
}

fn generate_borrowed_array_literal(
    emitter: &mut ExprEmitter<'_, '_>,
    arg: &HirExpression,
    target_ty: TypeId,
    marker: Option<AccessMarker>,
) -> Result<bool, CodegenError> {
    if !matches!(marker, Some(AccessMarker::Ref | AccessMarker::Mut)) {
        return Ok(false);
    }
    let Type::Array(element_ty) = type_from_id(target_ty, emitter.types) else {
        return Ok(false);
    };
    let HirExpressionKind::Array(elements) = &arg.kind else {
        return Ok(false);
    };
    if elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Spread(_)))
    {
        return Ok(false);
    }

    emitter.writer.write("vec![");
    for (index, element) in elements.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        let HirArrayElement::Expr(element) = element else {
            continue;
        };
        // A nullable element slot (`list<T ∪ none>`) stores `Option<T>`: a
        // present value wraps, with any clone inside the `Some`.
        let wraps_some = crate::type_shape::type_id_is_option(element_ty, emitter.types)
            && !expr_may_already_produce_option(emitter.codegen, element, emitter.types);
        if wraps_some {
            emitter.writer.write("Some(");
            emitter.expr_as_type(
                element,
                crate::type_shape::option_inner_or_self(element_ty, emitter.types),
            )?;
        } else {
            emitter.expr_as_type(element, element_ty)?;
        }
        // SCR-07: plan rows decide per-element duplicate-then-own; the
        // trivial-copy shape query remains only as the unplanned fallback.
        let clones = match crate::expr::planned_clone_at(emitter.codegen, element.id)? {
            Some(planned) => planned,
            None => !type_is_trivially_copy_call_arg(element_ty, emitter.types),
        };
        if clones {
            emitter.writer.write(".clone()");
        }
        if wraps_some {
            emitter.writer.write(")");
        }
    }
    emitter.writer.write("]");
    Ok(true)
}

fn call_arg_is_function_typed_binding(emitter: &ExprEmitter<'_, '_>, arg: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = arg.kind else {
        return false;
    };
    emitter
        .codegen
        .binding_type(def_id)
        .or(arg.ty)
        .is_some_and(|ty| {
            let (_, payload) = emitter.types.peel_access_marker(ty);
            matches!(type_from_id(payload, emitter.types), Type::Func(_))
        })
}

fn peel_access_and_alias(mut type_id: TypeId, types: &TypeTable) -> TypeId {
    loop {
        let (_, payload) = types.peel_access_marker(type_id);
        match type_from_id(payload, types) {
            Type::Alias(_, inner) => type_id = inner,
            _ => return payload,
        }
    }
}

fn peel_applied_base(mut type_id: TypeId, types: &TypeTable) -> TypeId {
    loop {
        let payload = peel_access_and_alias(type_id, types);
        match type_from_id(payload, types) {
            Type::Applied(base, _) => type_id = base,
            _ => return payload,
        }
    }
}

/// Whether transferring a `Path` of `type_id` by value moves a non-`Copy`
/// carrier in Rust (causing E0382 on any later read) and therefore needs
/// `.clone()` when no `representation_plan` row overrides it.
///
/// External/runtime carriers without a compiler-proven `Clone` impl are left
/// uncloned. A `Sermo` clone shares the conversation and caller lease.
/// Shared-state classes
/// (`Rc<RefCell<...>>`) clone only the handle, preserving Faber aliasing
/// semantics.
pub(crate) fn path_type_clones_on_transfer(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
) -> bool {
    let payload = peel_access_and_alias(type_id, types);
    // A tuple is `Copy` only when every element is; a `(String, i64)` or
    // `(V, u32)` transferred by value moves the source binding (E0382 on reuse).
    if let Type::Tuple(elements) = type_from_id(payload, types) {
        return elements
            .iter()
            .any(|element| !type_is_trivially_copy_call_arg(*element, types));
    }
    if let Type::Option(inner) = type_from_id(payload, types) {
        return !type_is_trivially_copy_call_arg(inner, types);
    }
    let carrier_id = peel_applied_base(payload, types);
    match type_from_id(carrier_id, types) {
        Type::Struct(def_id) | Type::Enum(def_id) => {
            codegen.is_frame_stream_def(def_id) || codegen.library_runtime_type(def_id).is_none()
        }
        Type::Array(_)
        // A bounded list lowers to the owned `ListaN<T, N>` carrier
        // (`OctetiN<N>` for `list<b8, size N>`): runtime `Clone` but no
        // `Copy`, so a by-value transfer must clone like a `Vec` does —
        // a bare move is E0382 when the caller reuses the binding.
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::BoundedBytes { .. }
        | Type::Pages { .. }
        | Type::Map(_, _)
        | Type::Record(_)
        // D9.2: a union value is a sealed wrapper enum (or value);
        // transferring it by value must not move the source binding.
        | Type::Union(_)
        | Type::Set(_)
        | Type::Tensor(_, _)
        | Type::Primitive(Primitive::String | Primitive::Bytes | Primitive::Ascii)
        // The unbounded `inf` is a heap bignum.
        | Type::SizedNumeric(_, radix_types::NumericWidth::Inf)
        // A generic `T` carries the `Clone` carrier bound; transferring it
        // by value (e.g. to a D1.1 bound method) must not move it.
        | Type::Param(_) => true,
        _ => false,
    }
}

/// Whether `expr` is a `Path` whose value transfer moves a non-`Copy` carrier
/// and needs `.clone()` when no `representation_plan` row overrides it.
pub(crate) fn path_value_clones_on_transfer(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    let HirExpressionKind::Path(def_id) = expr.kind else {
        return false;
    };
    if codegen.variant_info(def_id).is_some() {
        return false;
    }
    let binding_ty = codegen.binding_type(def_id);
    if binding_ty.is_none()
        && !codegen.binding_is_parameter(def_id)
        && codegen.current_self_def() != Some(def_id)
        && !codegen.const_item_is_lazy(def_id)
        && expr.ty.is_some_and(|ty| {
            matches!(
                type_from_id(peel_access_and_alias(ty, types), types),
                Type::Primitive(Primitive::String)
            )
        })
    {
        // `&'static str` const items are already promoted via `.to_string()`.
        return false;
    }
    binding_ty
        .or(expr.ty)
        .is_some_and(|ty| path_type_clones_on_transfer(codegen, ty, types))
}

pub(in crate::expr) fn call_arg_clones_owned_path(
    codegen: &RustCodegen<'_>,
    arg: &HirExpression,
    types: &TypeTable,
) -> bool {
    if let HirExpressionKind::Field(_, _) = arg.kind {
        let Some(ty) = arg.ty else {
            return false;
        };
        let (_, payload) = types.peel_access_marker(ty);
        return !type_is_trivially_copy_call_arg(payload, types);
    }
    path_value_clones_on_transfer(codegen, arg, types)
}

/// A mutable argument can invalidate a loan from the same list. Different
/// first fields of a receiver are disjoint (e.g. trees and type caches).
fn indexed_argument_overlaps_mutation(
    codegen: &RustCodegen<'_>,
    arg: &HirExpression,
    args: &[HirCallArg],
) -> bool {
    let Some(root) = super::receiver_place_root(codegen, arg) else {
        return true;
    };
    args.iter().any(|other| {
        matches!(other.marker, Some(radix_hir::HirArgMarker::Mut))
            && super::receiver_place_root(codegen, &other.expr) == Some(root)
            && !matches!(
                (crate::module::root_place_field(arg), crate::module::root_place_field(&other.expr)),
                (Some(left), Some(right)) if left != right
            )
    })
}
