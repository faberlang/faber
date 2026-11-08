//! Registration and generic HIR enum synthesis for capture outcomes `trapped<R, T>`.
//!
//! The canonical variants are `returned { value: R }` and `thrown { error: T }`. Registration
//! creates the enum identity and parent-scoped variant rows before declaration collection;
//! it does not reserve the variants as bare lexical names. Reader aliases belong to `locale`.
//! `lower::expr` marks capture boundaries as uses, while `passes::typecheck::control` solves
//! their success/error types. Neither capture execution nor channel checking happens here.
//!
//! Resolver, type table, interner, and HIR items must belong to one analysis. Injection runs at
//! the end of HIR lowering when an interned application or the resolver's capture-use flag
//! requests the enum, before a capture's type necessarily exists. It reuses registered enum
//! and variant IDs, allocates generic parameter IDs, and appends at most one synthetic item.
//! Missing registration, use, or variant rows silently suppress injection without diagnostics.
//! Registration asserts uniqueness in debug builds; effects otherwise stay in compiler memory,
//! with no files, processes, or runtime evaluation. See `builtins` for the phase gateway.

use crate::{Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::{
    DefId, HirEnum, HirId, HirItem, HirItemKind, HirTypeParam, HirTypeParamConstraint, HirVariant,
    HirVariantField,
};
use radix_lexer::{Interner, Span};

/// Canonical spellings of the genus, its variants, fields, and parameters.
///
/// The locale packs may surface other reader spellings; these are the names
/// used in resolver and HIR identities.
const TRAPPED_NAME: &str = "trapped";
/// Canonical success variant name in the enum-scoped namespace.
const RETURNED_VARIANT: &str = "returned";
/// Canonical alternate-exit variant name in the enum-scoped namespace.
const THROWN_VARIANT: &str = "thrown";
/// Success variant payload field name.
const VALUE_FIELD: &str = "value";
/// Thrown variant payload field name.
const ERROR_FIELD: &str = "error";
/// First generic parameter: the capture body's success type.
const RESULT_PARAM: &str = "R";
/// Second generic parameter: the solved error channel.
const ERROR_PARAM: &str = "T";

/// Register the builtin `trapped` genus in the resolver.
///
/// Normal analysis installs this canonical type before collecting user declarations. The
/// enum and variant IDs come from the builtin low range, leaving the ordinary definition
/// counter unchanged. The variant names live only in the per-union namespace
/// (`define_builtin_variant`), never as bare resolver symbols, so another
/// union in the same module may reuse the spellings. Registration is
/// idempotent: an existing type binding for the name is left untouched, without installing
/// the builtin slot or variants. Call with coherent analysis tables before user collection.
/// This creates symbols with default spans but no HIR; its definition attempts run in every
/// build profile.
///
/// # Panics
///
/// In debug builds, panics if defining the enum fails or a variant name is already registered
/// under the fresh parent. A failed enum definition does not publish the builtin slot or define
/// variants. Variant failures emit no diagnostics and are not rolled back in release.
pub fn register(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    let name = interner.intern(TRAPPED_NAME);
    if resolver.lookup_type(name).is_some() {
        return;
    }

    let def_id = resolver.fresh_builtin_def_id();
    let defined = resolver.define(crate::Symbol {
        def_id,
        name,
        kind: SymbolKind::Enum,
        ty: Some(types.intern(Type::Enum(def_id))),
        mutable: false,
        span: Span::default(),
    });
    if defined.is_err() {
        debug_assert!(defined.is_ok(), "builtin trapped registers exactly once");
        return;
    }
    resolver.register_builtin_trapped_def_id(def_id);
    for variant in [RETURNED_VARIANT, THROWN_VARIANT] {
        let defined =
            resolver.define_builtin_variant(def_id, interner.intern(variant), Span::default());
        debug_assert!(
            defined.is_some(),
            "builtin trapped defines each variant exactly once"
        );
    }
}

/// Lookup the builtin `trapped` definition id.
///
/// The primary source is the resolver slot filled at registration. The
/// fallback re-derives the id from the type namespace and keeps only
/// builtin ids, so a user-declared type that happens to be named `trapped`
/// — possible only when this genus was never registered — is not mistaken
/// for the builtin. `None` means neither source supplies a builtin-range identity. The fallback
/// checks the ID band, not enum kind or provenance, and may intern the canonical name even when
/// absent. `interner` must be the resolver's analysis interner; a populated slot avoids that
/// mutation entirely.
#[must_use]
pub fn def_id(resolver: &Resolver, interner: &mut Interner) -> Option<DefId> {
    if let Some(def_id) = resolver.builtin_trapped_def_id() {
        return Some(def_id);
    }
    let name = interner.intern(TRAPPED_NAME);
    resolver
        .lookup_type(name)
        .filter(|def_id| def_id.is_builtin())
}

/// The `trapped<R, T>` application for one capture boundary: `R` is the
/// body's success type, `T` the solved error channel.
///
/// The argument order is fixed — success type first, error type second —
/// and matches the type-parameter order of the injected HIR enum, so the
/// application and the declaration use the same order. Supply the registered enum definition
/// from this analysis and success/error IDs from `types`. The constructor does not validate
/// any of them or mark the resolver's capture-use flag; it interns the nominal base and applied
/// type and returns a table-local ID.
#[must_use]
pub fn applied_type(
    types: &mut TypeTable,
    def_id: DefId,
    success: TypeId,
    error: TypeId,
) -> TypeId {
    let base = types.intern(Type::Enum(def_id));
    types.intern(Type::Applied(
        base,
        vec![
            radix_types::AppliedArg::Type(success),
            radix_types::AppliedArg::Type(error),
        ],
    ))
}

/// Return whether any type applied the builtin `trapped` genus.
///
/// Type lowering interns `trapped<R, T>` as `Applied(Enum(def), [R, T])`, so
/// the table already answers "does the program name it" without a second
/// syntax walk that could disagree with type lowering about what a type
/// position is. A `capta { ... }` boundary applies the genus implicitly
/// through its later re-typed result, so lowering marks the resolver flag before the type
/// exists. The flag short-circuits the linear table scan. Base identity alone counts as use:
/// argument count/kind and reachability are not checked here. Indices that do not fit `u32`
/// are skipped rather than converted to a different type ID.
fn is_applied(types: &TypeTable, def_id: DefId, resolver: &Resolver) -> bool {
    resolver.builtin_trapped_applied()
        || (0..types.type_count())
            .filter_map(|index| u32::try_from(index).ok())
            .any(|index| {
                let Type::Applied(base, _) = types.get(TypeId(index)) else {
                    return false;
                };
                matches!(types.get(*base), Type::Enum(found) if *found == def_id)
            })
}

/// Append the builtin `trapped<R, T>` enum item to lowered HIR when a type
/// applies it.
///
/// Nothing is appended when the genus is not registered, when nothing
/// applied it, or when the item list already carries its definition id
/// (the guard keeps a repeated injection from duplicating the item).
/// Spans and the `HirId` are placeholders: the item is compiler-owned and
/// has no source location. The variant definition ids are the ones
/// registration entered in the per-union namespace, so patterns already
/// resolved against them keep working; if those rows are missing the item
/// is skipped, which is defense in depth — registration defines both
/// variants before normal lowering can use the genus. All inputs must share one analysis;
/// generic parameter IDs advance the ordinary resolver counter. Missing variant rows can
/// still intern parameter/field names and types before the function returns without an item.
/// Empty common fields and annotations describe no additional payloads or behavior. This
/// operation constructs a declaration before typechecking, not an acceptance certificate.
pub fn inject_hir_item(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    let Some(def_id) = def_id(resolver, interner) else {
        return;
    };
    if !is_applied(types, def_id, resolver) || items.iter().any(|item| item.def_id == def_id) {
        return;
    }

    let result_param = interner.intern(RESULT_PARAM);
    let error_param = interner.intern(ERROR_PARAM);
    let value = HirVariantField {
        name: interner.intern(VALUE_FIELD),
        ty: types.intern(Type::Param(result_param)),
        span: Span::default(),
    };
    let error = HirVariantField {
        name: interner.intern(ERROR_FIELD),
        ty: types.intern(Type::Param(error_param)),
        span: Span::default(),
    };
    let (Some(returned_def), Some(thrown_def)) = (
        resolver.variant_child(def_id, interner.intern(RETURNED_VARIANT)),
        resolver.variant_child(def_id, interner.intern(THROWN_VARIANT)),
    ) else {
        return;
    };

    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Enum(HirEnum {
            name: interner.intern(TRAPPED_NAME),
            type_params: vec![
                HirTypeParam {
                    def_id: resolver.fresh_def_id(),
                    kind: radix_syntax::GenericParamKind::Typus,
                    name: result_param,
                    span: Span::default(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                },
                HirTypeParam {
                    def_id: resolver.fresh_def_id(),
                    kind: radix_syntax::GenericParamKind::Typus,
                    name: error_param,
                    span: Span::default(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                },
            ],
            commune_fields: Vec::new(),
            variants: vec![
                HirVariant {
                    def_id: returned_def,
                    name: interner.intern(RETURNED_VARIANT),
                    fields: vec![value],
                    span: Span::default(),
                },
                HirVariant {
                    def_id: thrown_def,
                    name: interner.intern(THROWN_VARIANT),
                    fields: vec![error],
                    span: Span::default(),
                },
            ],
        }),
        span: Span::default(),
    });
}

#[cfg(test)]
#[path = "trapped_test.rs"]
mod trapped_test;
