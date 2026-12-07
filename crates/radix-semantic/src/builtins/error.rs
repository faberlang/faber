//! Registration and HIR declaration synthesis for the error-channel carrier `erratum<T>`.
//!
//! Analysis setup reserves the canonical type name before declaration collection. At the end
//! of AST-to-HIR lowering, an interned application of that identity triggers a generic struct
//! declaration with one required `payload: T` field. Error-channel checking and catch-binding
//! rules belong to `passes::typecheck`; this module does not validate payloads or execute errors.
//!
//! Callers must keep the resolver, type table, interner, and HIR items from the same analysis.
//! Registration skips any existing type binding; lookup accepts only a builtin-range identity.
//! Injection reuses that identity, allocates field/parameter definitions, and appends at most one
//! item with synthetic source metadata. Missing registration or use leaves the item list unchanged.
//! No diagnostics, files, or processes are produced. Registration asserts uniqueness in debug
//! builds; it does not return a recoverable source error. The gateway is
//! `builtins::inject_hir_items`.

use crate::{Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::{
    DefId, HirField, HirId, HirItem, HirItemKind, HirStruct, HirTypeParam, HirTypeParamConstraint,
};
use radix_lexer::{Interner, Span};

// Canonical declaration, field, and parameter names; reader aliases are owned by locale packs.
const ERRATUM_NAME: &str = "erratum";
const PAYLOAD_FIELD: &str = "payload";
const PAYLOAD_PARAM: &str = "T";

/// Reserve the canonical `erratum` type name during analysis setup.
///
/// Supply the resolver, type table, and interner of one analysis, before collecting user
/// declarations. An existing type binding is left untouched, whether builtin or user-owned;
/// it does not prove this builtin was registered. Otherwise an immutable struct symbol with
/// a default span is installed using a builtin-range ID, without consuming a user definition ID.
/// No HIR item or field metadata is installed here, and no diagnostic is emitted.
///
/// # Panics
///
/// In debug builds, panics if defining the symbol fails after the type-name check, for example
/// on a conflicting non-type binding in the current scope. The definition attempt also runs in
/// release builds, but its error is not reported there.
pub fn register(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    let name = interner.intern(ERRATUM_NAME);
    if resolver.lookup_type(name).is_some() {
        return;
    }

    let def_id = resolver.fresh_builtin_def_id();
    let defined = resolver.define(crate::Symbol {
        def_id,
        name,
        kind: SymbolKind::Struct,
        ty: Some(types.intern(Type::Struct(def_id))),
        mutable: false,
        span: Span::default(),
    });
    debug_assert!(
        defined.is_ok(),
        "builtin error carrier registers exactly once"
    );
}

/// Look up the visible canonical `erratum` type and accept only a builtin-range ID.
///
/// `None` means no visible type has that name, or its ID is outside the builtin range. This
/// checks the allocation band, not the symbol kind or registration provenance. The name may be
/// added to `interner`, which must be the resolver's own analysis interner.
#[must_use]
pub fn def_id(resolver: &Resolver, interner: &mut Interner) -> Option<DefId> {
    let name = interner.intern(ERRATUM_NAME);
    resolver
        .lookup_type(name)
        .filter(|def_id| def_id.is_builtin())
}

/// Return whether any type applied the builtin `erratum` genus.
///
/// Lowering interns `erratum<T>` as `Applied(Struct(def), [T])`, so the table
/// already answers "does the program name it" without a second syntax walk
/// that could disagree with type lowering about what a type position is. The
/// scan is linear in table size and runs at injection time. It checks only the base identity,
/// not argument count or kind; type lowering/checking owns those rules.
fn is_applied(types: &TypeTable, def_id: DefId) -> bool {
    (0..types.type_count()).any(|index| {
        let Type::Applied(base, _) = types.get(TypeId(
            u32::try_from(index).expect("type table index fits u32"),
        )) else {
            return false;
        };
        matches!(types.get(*base), Type::Struct(found) if *found == def_id)
    })
}

/// Append the builtin `erratum<T>` struct item to lowered HIR when a type
/// applies it.
///
/// No-op when the genus was never registered, when no interned type applies
/// it, or when an item with this definition id already exists. The payload
/// field's type is the type parameter `T` itself, so one injected item serves
/// every instantiation. The synthesized item carries a default span and the
/// placeholder `HirId(0)`: it has no authored source site, and consumers must
/// not read those as source-anchored identities. All inputs must belong to the same analysis;
/// newly allocated field/parameter IDs come from the resolver's ordinary definition counter.
/// Missing use or an existing item is not an error and emits no diagnostic. The use test scans
/// all interned types, not only types still reachable from the HIR.
///
/// # Panics
///
/// Panics if a scanned type-table index cannot fit in `u32`, or if an inspected applied base
/// is outside the table. A coherent type table must keep its stored IDs valid.
pub fn inject_hir_item(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    let Some(def_id) = def_id(resolver, interner) else {
        return;
    };
    if !is_applied(types, def_id) || items.iter().any(|item| item.def_id == def_id) {
        return;
    }

    let payload_param = interner.intern(PAYLOAD_PARAM);
    let payload_ty = types.intern(Type::Param(payload_param));
    let payload = HirField {
        def_id: resolver.fresh_def_id(),
        name: interner.intern(PAYLOAD_FIELD),
        ty: payload_ty,
        sponte: false,
        modifier: None,
        annotations: Vec::new(),
        init: None,
        span: Span::default(),
    };

    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern(ERRATUM_NAME),
            type_params: vec![HirTypeParam {
                domain: None,
                def_id: resolver.fresh_def_id(),
                kind: radix_syntax::GenericParamKind::Type,
                name: payload_param,
                span: Span::default(),
                constraint: HirTypeParamConstraint::Any,
                default: None,
            }],
            fields: vec![payload],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: Span::default(),
    });
}

#[cfg(test)]
#[path = "error_test.rs"]
mod erratum_test;
