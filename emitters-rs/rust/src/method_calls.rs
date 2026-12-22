//! Receiver-qualified method definition lookup for Rust codegen.
//!
//! Failable propagation and `?` emission must key method calls by resolved
//! definition identity, not bare method symbols. This module builds indexes from
//! HIR and resolves call sites using namespace or struct owner plus method name.
//!
//! Heritage (U2): the index carries the merged method view — inherited
//! methods register under the child genus too, so failable propagation and
//! receiver analysis resolve `child.parent_method()` calls.

use crate::type_shape::type_from_id;
use handroll::FxHashMap;
use radix_hir::{DefId, HirExpression, HirItemKind, HirModule};
use radix_lexer::Symbol;
use radix_types::{Type, TypeId, TypeTable};

pub(super) type MethodDefIndex = FxHashMap<(DefId, Symbol), DefId>;

pub(super) fn collect_struct_method_defs(hir: &HirModule) -> MethodDefIndex {
    let mut index = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for method in &strukt.methods {
            index.insert((item.def_id, method.func.name), method.def_id);
        }
    }
    index
}

fn struct_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    match type_from_id(ty, types) {
        Type::Struct(def) => Some(def),
        Type::Ref(_, inner) | Type::Applied(inner, _) => struct_def_from_type(inner, types),
        _ => None,
    }
}

/// Struct definition a receiver *type* names, peeling access markers and
/// generic application the way a receiver expression's own type would.
pub(super) fn struct_def_of_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    struct_def_from_type(ty, types)
}

/// Resolve a method on a receiver *type* rather than a receiver expression.
///
/// An optional-chain call (`object?.method(..)`) keys the lookup by the
/// option's payload type, because the object expression itself carries
/// `Option<T>` and no receiver of the plain `MethodCall` shape exists.
pub(super) fn resolve_method_def_on_type(
    struct_method_defs: &MethodDefIndex,
    receiver_ty: TypeId,
    method: Symbol,
    types: &TypeTable,
) -> Option<DefId> {
    let struct_def = struct_def_from_type(receiver_ty, types)?;
    struct_method_defs.get(&(struct_def, method)).copied()
}

/// Method definition a genus union member declares under `method` (D9.2
/// per-member dispatch keys each arm by the member type, not the receiver).
pub(super) fn resolve_member_method_def(
    struct_method_defs: &MethodDefIndex,
    member_ty: TypeId,
    method: Symbol,
    types: &TypeTable,
) -> Option<DefId> {
    let struct_def = struct_def_from_type(member_ty, types)?;
    struct_method_defs.get(&(struct_def, method)).copied()
}

pub(super) fn resolve_method_call_def(
    struct_method_defs: &MethodDefIndex,
    receiver: &HirExpression,
    method: Symbol,
    types: Option<&TypeTable>,
) -> Option<DefId> {
    let types = types?;
    let receiver_ty = receiver.ty?;
    let struct_def = struct_def_from_type(receiver_ty, types)?;
    struct_method_defs.get(&(struct_def, method)).copied()
}
