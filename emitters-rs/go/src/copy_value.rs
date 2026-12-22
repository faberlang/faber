//! Independent copies for `copy` bindings, `copy` parameters and `← copy x`.
//!
//! A Go assignment copies a struct's words but shares every slice and map the
//! words point at. A `copy` marker promises the opposite: the new value can be
//! written without the source ever seeing it. This module spells, from the
//! static type alone, the Go expression that produces that independent value:
//! slices and maps are rebuilt (element by element when the element itself
//! holds storage), pointers are re-pointed at a copied pointee, and a genus (a
//! `*T`) is cloned (`c := *v`) with its collection fields rebuilt on the clone.
//! A dense tensor deep-copies through its carrier's `Materialize`. A shape
//! whose storage the emitter cannot see (a dynamic value, a generic parameter,
//! a tuple, the rest of the tensor family) is refused by name rather than
//! copied shallowly.

use crate::GoCodegen;
use crate::types::type_to_go;
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_types::{AppliedArg, Primitive, Type, TypeId};
use std::fmt::Write as _;

/// Deepest genus/pointer nesting the copy spelling follows before it refuses a
/// self-referential shape.
const MAX_DEPTH: usize = 8;

/// The Go expression for an independent copy of `src` (a Go value of type
/// `ty`), or `None` when a plain Go assignment already yields one.
///
/// # Errors
///
/// Returns a `go_copy_unsupported` error when `ty` holds storage this backend
/// cannot copy.
pub(crate) fn copy_expr(
    codegen: &GoCodegen<'_>,
    ty: TypeId,
    src: &str,
) -> Result<Option<String>, CodegenError> {
    let result = copy_at(codegen, ty, src, 0, Params::Unbound)?;
    if let Some(expr) = result {
        if !expr.contains("faberCopyMemo") {
            return Ok(Some(expr));
        }
        let go_ty = type_to_go(codegen, ty)?;
        Ok(Some(format!(
            "func() {go_ty} {{ faberCopyMemo := make(map[any]any); _ = faberCopyMemo; return {expr} }}()"
        )))
    } else {
        Ok(None)
    }
}

/// What a generic parameter stands for while the fields of an instantiated
/// generic genus are copied. The Go carrier is `*Box[int]`: the struct clone
/// is the same as a plain genus, but its field types still mention `T`.
#[derive(Clone, Copy)]
enum Params {
    /// Not inside a generic genus: a parameter has no known storage.
    Unbound,
    /// One type argument: every parameter is that argument.
    Arg(TypeId),
    /// Several type arguments, none holding storage: a parameter is a plain
    /// value.
    Direct,
}

/// A valid feature this crate has not implemented yet.
fn not_yet(what: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("`copy` of a value holding {what} is not supported by the Go backend"),
        vec![
            DiagnosticArg::new("issue", "go_copy_unsupported"),
            DiagnosticArg::new("kind", what),
        ],
    )
}

/// A bare identifier or field chain: safe to repeat in the spelling.
fn is_simple_place(src: &str) -> bool {
    !src.is_empty()
        && src
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
}

/// `ty` with every reference and alias wrapper stripped.
fn peel_ref_alias(codegen: &GoCodegen<'_>, mut ty: TypeId) -> TypeId {
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    ty
}

fn slice_clone(go_ty: &str, src: &str) -> String {
    if is_simple_place(src) {
        format!("append({src}[:0:0], {src}...)")
    } else {
        format!("func(s {go_ty}) {go_ty} {{ return append(s[:0:0], s...) }}({src})")
    }
}

/// A genus is a `*T`, so an assignment shares the allocation: the copy is a
/// fresh struct (`c := *v`) with every collection or nested genus field
/// rebuilt on it, returned by address. The clone is nil-guarded: nil is `none`
/// for an option or a `sponte` slot, and the zero value of a genus cell.
fn genus_clone(
    codegen: &GoCodegen<'_>,
    def: radix_types::DefId,
    go_ty: &str,
    src: &str,
    depth: usize,
    params: Params,
) -> Result<String, CodegenError> {
    let name = codegen.resolve_def(def);
    if name == "sermo" || !codegen.is_struct_def(def) {
        return Err(not_yet(&format!(
            "the type `{name}`, whose fields are not known here"
        )));
    }
    let mut assigns = Vec::new();
    for field in codegen.struct_fields(def).unwrap_or(&[]) {
        let Some(field_ty) = codegen.struct_field_type(def, *field) else {
            continue;
        };
        let go_field = crate::decl::capitalize(codegen.resolve_symbol(*field));
        let place = format!("c.{go_field}");
        if let Some(copied) = copy_at(codegen, field_ty, &place, depth + 1, params)? {
            assigns.push(format!("{place} = {copied}; "));
        }
    }
    Ok(format!(
        "func(v {go_ty}) {go_ty} {{ if v == nil {{ return nil }}; if seen, ok := faberCopyMemo[v]; ok {{ return seen.({go_ty}) }}; c := *v; faberCopyMemo[v] = &c; {}return &c }}({src})",
        assigns.concat()
    ))
}

#[allow(clippy::too_many_lines)]
fn copy_at(
    codegen: &GoCodegen<'_>,
    ty: TypeId,
    src: &str,
    depth: usize,
    params: Params,
) -> Result<Option<String>, CodegenError> {
    if depth > MAX_DEPTH {
        return Err(not_yet("a self-referential type"));
    }
    let peeled = peel_ref_alias(codegen, ty);
    let go_ty = go_type_in(codegen, ty, params)?;
    match codegen.types.get(peeled) {
        Type::Array(elem)
        | Type::Cursor(elem)
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::BoundedQueue { element: elem, .. }
        | Type::BoundedStack { element: elem, .. } => {
            match copy_at(codegen, *elem, "e", depth + 1, params)? {
                None => Ok(Some(slice_clone(&go_ty, src))),
                Some(elem_copy) => Ok(Some(format!(
                    "func(s {go_ty}) {go_ty} {{ if s == nil {{ return nil }}; out := make({go_ty}, len(s)); for i, e := range s {{ out[i] = {elem_copy} }}; return out }}({src})"
                ))),
            }
        }
        Type::Map(..) | Type::Set(_) if mentions_param(codegen, ty) => {
            Err(not_yet(GENERIC_STORAGE))
        }
        Type::Map(_, value) => {
            let value_copy =
                copy_at(codegen, *value, "e", depth + 1, params)?.unwrap_or_else(|| "e".to_owned());
            Ok(Some(format!(
                "func(m {go_ty}) {go_ty} {{ if m == nil {{ return nil }}; out := make({go_ty}, len(m)); for k, e := range m {{ out[k] = {value_copy} }}; return out }}({src})"
            )))
        }
        Type::Set(_) => Ok(Some(format!(
            "func(m {go_ty}) {go_ty} {{ if m == nil {{ return nil }}; out := make({go_ty}, len(m)); for k, e := range m {{ out[k] = e }}; return out }}({src})"
        ))),
        Type::Option(inner) => {
            // Nested options collapse to one pointer in the Go carrier.
            let mut pointee = *inner;
            while let Type::Option(next) = codegen.types.get(pointee) {
                pointee = *next;
            }
            // An option of a genus is the genus pointer itself, nil is none:
            // the clone is the genus clone behind a nil guard, with no second
            // pointer layer.
            let peeled_pointee = peel_ref_alias(codegen, pointee);
            if matches!(
                codegen.types.get(peeled_pointee),
                Type::Struct(_) | Type::Applied(..)
            ) {
                return copy_at(codegen, peeled_pointee, src, depth, params);
            }
            let pointee_copy = copy_at(codegen, pointee, "(*p)", depth + 1, params)?
                .unwrap_or_else(|| "*p".to_owned());
            Ok(Some(format!(
                "func(p {go_ty}) {go_ty} {{ if p == nil {{ return nil }}; c := {pointee_copy}; return &c }}({src})"
            )))
        }
        Type::Struct(def) => genus_clone(codegen, *def, &go_ty, src, depth, params).map(Some),
        Type::Applied(base, args) => applied_genus_clone(codegen, *base, args, &go_ty, src, depth),
        Type::Param(_) => match params {
            Params::Arg(arg) => copy_at(codegen, arg, src, depth + 1, Params::Unbound),
            Params::Direct => Ok(None),
            Params::Unbound => Err(not_yet("a generic type")),
        },
        Type::Enum(def) => {
            let payload = codegen.enum_variants(*def).iter().any(|variant| {
                codegen
                    .variant_fields(*variant)
                    .is_some_and(|f| !f.is_empty())
            });
            if payload {
                Err(not_yet("a discretio with payload variants"))
            } else {
                Ok(None)
            }
        }
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
            Ok(Some(slice_clone(&go_ty, src)))
        }
        // A bounded text/ascii buffer is a Go `string`: immutable, so a plain
        // assignment already yields an independent value and the copy is a
        // no-op. The bounded explicit values are values, never shared carriers
        // (operator ruling, issue 3566).
        Type::BoundedString { .. } | Type::BoundedAscii { .. } => Ok(None),
        Type::Primitive(Primitive::Json) => Err(not_yet("a json object")),
        Type::Primitive(Primitive::Value) => Err(not_yet("a dynamic value")),
        Type::Primitive(Primitive::Unknown) => Err(not_yet("an unknown-typed value")),
        Type::Primitive(_)
        | Type::SizedNumeric(..)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::PolicyFloat(..)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Range(..)
        | Type::Func(_)
        | Type::Promise(_)
        | Type::PromiseFailable(..)
        | Type::AsyncCursor(..) => Ok(None),
        Type::Tuple(members) => tuple_clone(codegen, members, &go_ty, src, depth, params),
        Type::Record(_) => Err(not_yet("an anonymous record")),
        // A dense tensor is a struct value whose `data` and `shape` slices a
        // plain Go assignment would share, so the copy is the carrier's own
        // deep duplicate: `Materialize` allocates both slices anew and reads
        // `src` exactly once, so any expression shape is safe (TARGET: the Go
        // tensor carrier `rt.TensorTensor`). The register-family shapes claim
        // no recipe here.
        Type::Tensor(..) => Ok(Some(format!("{src}.Materialize()"))),
        Type::Matrix(..) => Ok(Some(format!("{src}.Duplicata()"))),
        Type::Vector(..) | Type::Sparse(..) => Err(not_yet("a tensor-family carrier")),
        _ => Err(not_yet("a value of a shape the Go copy does not know")),
    }
}

const GENERIC_STORAGE: &str = "a generic collection of a shape the Go copy cannot type here";

/// The Go spelling of `ty` with the enclosing generic genus's type argument
/// substituted for its parameter, so a closure typed from it names no
/// parameter that is out of scope at the copy site. Only the collection
/// shapes the copy rebuilds are substituted; any other shape that still
/// mentions a parameter is refused by name.
fn go_type_in(codegen: &GoCodegen<'_>, ty: TypeId, params: Params) -> Result<String, CodegenError> {
    let Params::Arg(arg) = params else {
        return type_to_go(codegen, ty);
    };
    if !mentions_param(codegen, ty) {
        return type_to_go(codegen, ty);
    }
    let peeled = peel_ref_alias(codegen, ty);
    match codegen.types.get(peeled) {
        Type::Param(_) => type_to_go(codegen, arg),
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::BoundedQueue { element: elem, .. }
        | Type::BoundedStack { element: elem, .. } => {
            Ok(format!("[]{}", go_type_in(codegen, *elem, params)?))
        }
        Type::Map(key, value) if !mentions_param(codegen, *key) => Ok(format!(
            "map[{}]{}",
            type_to_go(codegen, *key)?,
            go_type_in(codegen, *value, params)?
        )),
        _ => Err(not_yet(GENERIC_STORAGE)),
    }
}

/// Whether `ty` spells a type parameter anywhere inside it. A closure typed
/// from such a spelling would name a parameter that is not in scope at the copy
/// site.
fn mentions_param(codegen: &GoCodegen<'_>, ty: TypeId) -> bool {
    match codegen.types.get(ty) {
        Type::Param(_) => true,
        Type::Ref(_, inner)
        | Type::Alias(_, inner)
        | Type::Option(inner)
        | Type::Array(inner)
        | Type::Cursor(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::BoundedQueue { element: inner, .. }
        | Type::BoundedStack { element: inner, .. } => mentions_param(codegen, *inner),
        Type::Map(key, value) => mentions_param(codegen, *key) || mentions_param(codegen, *value),
        Type::Tuple(members) => members.iter().any(|m| mentions_param(codegen, *m)),
        Type::Applied(_, args) => args.iter().any(|arg| match arg {
            AppliedArg::Type(id) => mentions_param(codegen, *id),
            AppliedArg::Size(_) | AppliedArg::Policy(_) => false,
        }),
        _ => false,
    }
}

/// A generic genus (`*Box[int]`) is cloned like a plain genus; its fields are
/// copied with the type arguments standing in for the parameters.
fn applied_genus_clone(
    codegen: &GoCodegen<'_>,
    base: TypeId,
    args: &[AppliedArg],
    go_ty: &str,
    src: &str,
    depth: usize,
) -> Result<Option<String>, CodegenError> {
    let Type::Struct(def) = codegen.types.get(base) else {
        return Err(not_yet("a generic type"));
    };
    if !crate::types::is_genus_pointer(codegen, base) {
        return Err(not_yet("a generic type"));
    }
    let type_args: Vec<TypeId> = args
        .iter()
        .filter_map(|arg| match arg {
            AppliedArg::Type(id) => Some(*id),
            AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
        })
        .collect();
    let params = match type_args.as_slice() {
        [one] => Params::Arg(*one),
        many => {
            for arg in many {
                if copy_at(codegen, *arg, "x", depth + 1, Params::Unbound)?.is_some() {
                    return Err(not_yet(
                        "a generic genus with several type arguments, one of which holds storage",
                    ));
                }
            }
            Params::Direct
        }
    };
    genus_clone(codegen, *def, go_ty, src, depth, params).map(Some)
}

/// A tuple is a `[]any`: the clone rebuilds the slice and then each member
/// that holds storage from its asserted type.
fn tuple_clone(
    codegen: &GoCodegen<'_>,
    members: &[TypeId],
    go_ty: &str,
    src: &str,
    depth: usize,
    params: Params,
) -> Result<Option<String>, CodegenError> {
    let mut assigns = String::new();
    for (index, member) in members.iter().enumerate() {
        let member_go = type_to_go(codegen, *member)?;
        // A none member is an untyped nil `any`: assert with a comma-ok.
        let place = if member_go.starts_with('*') {
            format!("func() {member_go} {{ v, _ := t[{index}].({member_go}); return v }}()")
        } else {
            format!("t[{index}].({member_go})")
        };
        if let Some(copied) = copy_at(codegen, *member, &place, depth + 1, params)? {
            write!(assigns, "out[{index}] = {copied}; ").ok();
        }
    }
    Ok(Some(format!(
        "func(t {go_ty}) {go_ty} {{ if t == nil {{ return nil }}; out := append(t[:0:0], t...); {assigns}return out }}({src})"
    )))
}

/// Whether storing a register-class matrix or vector place must rebuild its
/// backing slice: Go assignment copies the carrier fields but shares `Data`.
/// A construction, conversion or call already yields its own value.
pub(crate) fn register_class_store_copies(
    codegen: &GoCodegen<'_>,
    value: &radix_hir::HirExpression,
) -> bool {
    let is_place = matches!(
        value.kind,
        radix_hir::HirExpressionKind::Path(_)
            | radix_hir::HirExpressionKind::Field(..)
            | radix_hir::HirExpressionKind::Index(..)
            | radix_hir::HirExpressionKind::NonNull(..)
    );
    is_place
        && value.ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(peel_ref_alias(
                    codegen,
                    codegen.types.peel_access_marker(ty).1,
                )),
                radix_types::Type::Vector(..) | radix_types::Type::Matrix(..)
            )
        })
}
