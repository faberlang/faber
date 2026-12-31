#![cfg(feature = "private-tests")]
//! Tests for the Resolver scope system.
//!
//! These tests prove that Symbol definition, name lookup, duplicate
//! rejection, and scope nesting behave correctly in the resolver.

use super::{Resolver, ScopeKind, Symbol, SymbolKind};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol as LexSymbol};

fn symbol(def_id: DefId, name: LexSymbol, kind: SymbolKind) -> Symbol {
    Symbol {
        def_id,
        name,
        kind,
        ty: None,
        mutable: false,
        span: Span::default(),
    }
}

fn linear_variant_child(
    resolver: &Resolver,
    parent_def_id: DefId,
    variant_name: LexSymbol,
) -> Option<DefId> {
    resolver
        .variant_parents_all()
        .into_iter()
        .find_map(|(variant_def_id, candidate_parent)| {
            if candidate_parent != parent_def_id {
                return None;
            }
            let symbol = resolver.get_symbol(variant_def_id)?;
            (symbol.kind == SymbolKind::Variant && symbol.name == variant_name)
                .then_some(variant_def_id)
        })
}

fn linear_lookup_variant_bare(resolver: &Resolver, name: LexSymbol) -> super::BareVariantLookup {
    let mut local_variant: Option<DefId> = None;
    let mut local_unions = 0usize;
    let mut single: Option<DefId> = None;
    let mut defining_unions = 0usize;
    for (variant_def_id, _parent_def_id) in resolver.variant_parents_all() {
        let Some(symbol) = resolver.get_symbol(variant_def_id) else {
            continue;
        };
        if symbol.kind == SymbolKind::Variant && symbol.name == name {
            defining_unions += 1;
            single = Some(variant_def_id);
            local_unions += 1;
            local_variant = Some(variant_def_id);
        }
    }
    if local_unions > 0 {
        return match local_variant {
            Some(def_id) if local_unions == 1 => super::BareVariantLookup::Single(def_id),
            _ => super::BareVariantLookup::Ambiguous {
                defining_unions: local_unions,
            },
        };
    }
    match (defining_unions, single) {
        (0, _) => super::BareVariantLookup::None,
        (1, Some(def_id)) => super::BareVariantLookup::Single(def_id),
        _ => super::BareVariantLookup::Ambiguous { defining_unions },
    }
}

#[test]
fn rejects_duplicate_names_in_same_scope() {
    let mut resolver = Resolver::new();
    let name = LexSymbol(1);
    let first = resolver.fresh_def_id();
    let second = resolver.fresh_def_id();

    assert_eq!(
        resolver.define(symbol(first, name, SymbolKind::Local)),
        Ok(first)
    );
    assert_eq!(
        resolver.define(symbol(second, name, SymbolKind::Param)),
        Err(name)
    );
    assert_eq!(resolver.lookup(name), Some(first));
    assert!(resolver.get_symbol(second).is_none());
}

#[test]
fn lookup_uses_nearest_shadowing_scope() {
    let mut resolver = Resolver::new();
    let name = LexSymbol(2);
    let outer = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(outer, name, SymbolKind::Local)),
        Ok(outer)
    );

    resolver.enter_scope(ScopeKind::Block);
    let inner = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(inner, name, SymbolKind::Param)),
        Ok(inner)
    );

    assert_eq!(resolver.lookup(name), Some(inner));
    resolver.exit_scope();
    assert_eq!(resolver.lookup(name), Some(outer));
}

#[test]
fn exit_scope_restores_shadow_deltas_in_reverse() {
    let mut resolver = Resolver::new();
    let name = LexSymbol(20);
    let outer = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(outer, name, SymbolKind::Local)),
        Ok(outer)
    );

    resolver.enter_scope(ScopeKind::Block);
    let inner = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(inner, name, SymbolKind::Param)),
        Ok(inner)
    );
    let inner_only_name = LexSymbol(21);
    let inner_only = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(inner_only, inner_only_name, SymbolKind::Local)),
        Ok(inner_only)
    );
    assert_eq!(resolver.lookup(name), Some(inner));
    assert_eq!(resolver.lookup(inner_only_name), Some(inner_only));
    resolver.exit_scope();
    assert_eq!(resolver.lookup(name), Some(outer));
    assert_eq!(resolver.lookup(inner_only_name), None);

    resolver.enter_scope(ScopeKind::Block);
    let type_def = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(type_def, name, SymbolKind::Struct)),
        Ok(type_def)
    );
    let module_def = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(module_def, name, SymbolKind::Module)),
        Ok(module_def)
    );
    assert_eq!(resolver.lookup(name), Some(module_def));
    resolver.exit_scope();
    assert_eq!(resolver.lookup(name), Some(outer));
}

#[test]
fn lookup_type_skips_value_shadowing() {
    let mut resolver = Resolver::new();
    let name = LexSymbol(3);
    let type_def = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(type_def, name, SymbolKind::Struct)),
        Ok(type_def)
    );

    resolver.enter_scope(ScopeKind::Block);
    let value_def = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(value_def, name, SymbolKind::Local)),
        Ok(value_def)
    );

    assert_eq!(resolver.lookup(name), Some(value_def));
    assert_eq!(resolver.lookup_type(name), Some(type_def));
}

#[test]
fn loop_context_does_not_cross_function_boundary() {
    let mut resolver = Resolver::new();

    resolver.enter_scope(ScopeKind::Loop);
    assert!(resolver.in_loop());

    resolver.enter_scope(ScopeKind::Function);
    assert!(resolver.in_function());
    assert!(!resolver.in_loop());
}

#[test]
fn exit_scope_keeps_global_scope_current() {
    let mut resolver = Resolver::new();

    resolver.exit_scope();

    assert_eq!(resolver.current().kind, ScopeKind::Global);
}

#[test]
fn lookup_returns_none_for_undefined_name() {
    let resolver = Resolver::new();
    let name = LexSymbol(999);

    assert_eq!(resolver.lookup(name), None);
    assert_eq!(resolver.lookup_type(name), None);
}

#[test]
fn lookup_in_empty_child_scope_falls_through_to_global() {
    let mut resolver = Resolver::new();
    let name = LexSymbol(10);
    let outer = resolver.fresh_def_id();
    assert_eq!(
        resolver.define(symbol(outer, name, SymbolKind::Local)),
        Ok(outer)
    );

    resolver.enter_scope(ScopeKind::Block);
    // Should still find the outer definition.
    assert_eq!(resolver.lookup(name), Some(outer));
    resolver.exit_scope();
}

#[test]
fn define_variant_scopes_identity_by_parent_and_keeps_bare_name_free() {
    let mut resolver = Resolver::new();
    let union_a = resolver.fresh_def_id();
    let union_b = resolver.fresh_def_id();
    let x_name = LexSymbol(100);

    let a_x = resolver
        .define_variant(union_a, x_name, Span::default())
        .expect("A.X registers");
    let b_x = resolver
        .define_variant(union_b, x_name, Span::default())
        .expect("B.X registers");

    // Parent-qualified identity: distinct DefIds under distinct parents.
    assert_ne!(a_x, b_x);
    assert_eq!(resolver.variant_child(union_a, x_name), Some(a_x));
    assert_eq!(resolver.variant_child(union_b, x_name), Some(b_x));

    // The bare name is NOT entered into the scope table.
    assert_eq!(resolver.lookup(x_name), None);

    // Bare resolution through the per-union namespace sees the ambiguity.
    assert_eq!(
        resolver.lookup_variant_bare(x_name),
        super::BareVariantLookup::Ambiguous { defining_unions: 2 }
    );
}

#[test]
fn define_variant_rejects_same_parent_duplicate() {
    let mut resolver = Resolver::new();
    let union = resolver.fresh_def_id();
    let x_name = LexSymbol(101);

    let first = resolver
        .define_variant(union, x_name, Span::default())
        .expect("first registers");
    assert!(
        resolver
            .define_variant(union, x_name, Span::default())
            .is_none()
    );
    assert_eq!(resolver.variant_child(union, x_name), Some(first));
}

#[test]
fn lookup_variant_bare_is_single_for_one_defining_union() {
    let mut resolver = Resolver::new();
    let union = resolver.fresh_def_id();
    let x_name = LexSymbol(102);

    let x = resolver
        .define_variant(union, x_name, Span::default())
        .expect("registers");
    assert_eq!(
        resolver.lookup_variant_bare(x_name),
        super::BareVariantLookup::Single(x)
    );

    let missing = LexSymbol(103);
    assert_eq!(
        resolver.lookup_variant_bare(missing),
        super::BareVariantLookup::None
    );
}

#[test]
fn indexed_variant_lookups_match_linear_reference() {
    let mut resolver = Resolver::new();
    let union_a = resolver.fresh_def_id();
    let union_b = resolver.fresh_def_id();
    let union_c = resolver.fresh_def_id();
    let x_name = LexSymbol(104);
    let y_name = LexSymbol(105);

    let a_x = resolver
        .define_variant(union_a, x_name, Span::default())
        .expect("A.X registers");
    let b_x = resolver
        .define_variant(union_b, x_name, Span::default())
        .expect("B.X registers");
    let c_y = resolver
        .define_variant(union_c, y_name, Span::default())
        .expect("C.Y registers");

    for (parent_def_id, variant_name) in [
        (union_a, x_name),
        (union_b, x_name),
        (union_c, y_name),
        (union_a, y_name),
    ] {
        assert_eq!(
            resolver.variant_child(parent_def_id, variant_name),
            linear_variant_child(&resolver, parent_def_id, variant_name),
        );
    }
    for name in [x_name, y_name, LexSymbol(106)] {
        assert_eq!(
            resolver.lookup_variant_bare(name),
            linear_lookup_variant_bare(&resolver, name),
        );
    }
    assert_eq!(resolver.variant_child(union_a, x_name), Some(a_x));
    assert_eq!(resolver.variant_child(union_b, x_name), Some(b_x));
    assert_eq!(resolver.variant_child(union_c, y_name), Some(c_y));
}

#[test]
fn bare_variant_lookup_prefers_user_parents_over_builtin_ones() {
    let mut resolver = Resolver::new();
    let builtin_union = resolver.fresh_builtin_def_id();
    let user_union = resolver.fresh_def_id();
    let second_user_union = resolver.fresh_def_id();
    let x_name = LexSymbol(107);

    let builtin_x = resolver
        .define_variant(builtin_union, x_name, Span::default())
        .expect("builtin union registers X");
    let user_x = resolver
        .define_variant(user_union, x_name, Span::default())
        .expect("user union registers X");
    assert!(builtin_union.is_builtin());
    assert!(!user_union.is_builtin());

    // A user union's existing bare spelling is not made ambiguous by the
    // compiler-installed prelude parent.
    assert_eq!(
        resolver.lookup_variant_bare(x_name),
        super::BareVariantLookup::Single(user_x)
    );
    assert_ne!(user_x, builtin_x);

    resolver
        .define_variant(second_user_union, x_name, Span::default())
        .expect("second user union registers X");
    assert_eq!(
        resolver.lookup_variant_bare(x_name),
        super::BareVariantLookup::Ambiguous { defining_unions: 2 }
    );
}

/// Producer-shaped interface exporting one enum with the given variant names.
fn imported_enum_interface(
    enum_name: &str,
    variants: &[&str],
) -> crate::file_interface::FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceEnumVariant, InterfaceNominalExport,
    };

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: enum_name.to_owned(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            name: enum_name.to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
            variants: variants
                .iter()
                .map(|variant| InterfaceEnumVariant {
                    name: (*variant).to_owned(),
                    fields: Vec::new(),
                })
                .collect(),
        }),
    });
    interface
}

#[test]
fn bare_variant_lookup_prefers_imported_parents_over_builtin_ones() {
    use crate::TypeTable;
    use std::collections::BTreeMap;

    let mut resolver = Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let x_name = interner.intern("X");

    // The prelude registers its fault families before any import installs, so
    // the builtin spelling exists first.
    let builtin_union = resolver.fresh_builtin_def_id();
    let builtin_x = resolver
        .define_variant(builtin_union, x_name, Span::default())
        .expect("builtin union registers X");
    assert_eq!(
        resolver.lookup_variant_bare(x_name),
        super::BareVariantLookup::Single(builtin_x)
    );

    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("math".to_owned(), imported_enum_interface("Kind", &["X"]))]),
            &mut interner,
            &mut types,
        )
        .expect("enum interface installs");

    // An imported enum sharing the spelling rebinds the bare name to the
    // import; the prelude parent must not shadow it.
    let imported_x = resolver
        .variant_parents_all()
        .into_iter()
        .find_map(|(variant_def_id, _parent_def_id)| {
            let symbol = resolver.get_symbol(variant_def_id)?;
            (symbol.name == x_name && variant_def_id != builtin_x).then_some(variant_def_id)
        })
        .expect("the import installs a second X variant");
    assert_eq!(
        resolver.lookup_variant_bare(x_name),
        super::BareVariantLookup::Single(imported_x)
    );
}

#[test]
fn bare_variant_lookup_two_imports_ambiguous_ignoring_builtin_ones() {
    use crate::TypeTable;
    use std::collections::BTreeMap;

    let mut resolver = Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let x_name = interner.intern("X");

    let builtin_union = resolver.fresh_builtin_def_id();
    resolver
        .define_variant(builtin_union, x_name, Span::default())
        .expect("builtin union registers X");

    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([
                ("left".to_owned(), imported_enum_interface("Left", &["X"])),
                ("right".to_owned(), imported_enum_interface("Right", &["X"])),
            ]),
            &mut interner,
            &mut types,
        )
        .expect("enum interfaces install");

    // Two imports sharing the spelling are ambiguous among themselves; the
    // prelude parent sharing the spelling is excluded from the count.
    assert_eq!(
        resolver.lookup_variant_bare(x_name),
        super::BareVariantLookup::Ambiguous { defining_unions: 2 }
    );
}

/// Producer-shaped interface whose exported enum carries one well-formed
/// variant and one whose payload field names a nominal the consumer cannot
/// resolve. The second variant's row stays in the enum's table but is flagged
/// `payload_unresolved` by the phase-2 remap.
fn imported_enum_with_unresolved_payload() -> crate::file_interface::FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceEnumVariant, InterfaceNominalExport,
        InterfaceNominalKind, InterfaceNominalType, InterfaceStructField, InterfaceTypeSnapshot,
    };

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Kind".to_owned(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            name: "Kind".to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
            variants: vec![
                InterfaceEnumVariant {
                    name: "Fine".to_owned(),
                    fields: Vec::new(),
                },
                InterfaceEnumVariant {
                    name: "Broken".to_owned(),
                    fields: vec![InterfaceStructField {
                        name: "payload".to_owned(),
                        ty: InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                            kind: InterfaceNominalKind::Struct,
                            name: "Missing".to_owned(),
                            identity: None,
                            kind_guessed: false,
                        }),
                        optional: false,
                        required: true,
                        default: None,
                        modifier: None,
                        visibility: radix_syntax::MemberVisibility::Public,
                    }],
                },
            ],
        }),
    });
    interface
}

#[test]
fn namespace_variant_value_position_flagged_row_is_pinned() {
    use crate::TypeTable;
    use std::collections::BTreeMap;

    let mut resolver = Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("mod".to_owned(), imported_enum_with_unresolved_payload())]),
            &mut interner,
            &mut types,
        )
        .expect("enum interface installs");

    let namespace = interner.intern("mod");
    let type_name = interner.intern("Kind");
    let fine = interner.intern("Fine");
    let broken = interner.intern("Broken");

    // The flagged row stays in the variant parent table (so the commune
    // projection can still arm it) but its payload identity is unknown.
    let enum_def = resolver
        .variant_parents_all()
        .into_iter()
        .find_map(|(variant_def, parent_def)| {
            let symbol = resolver.get_symbol(variant_def)?;
            (symbol.name == fine).then_some(parent_def)
        })
        .expect("the enum's parent link survives install");
    let broken_def = resolver
        .variant_parents_all()
        .into_iter()
        .find_map(|(variant_def, parent_def)| {
            let symbol = resolver.get_symbol(variant_def)?;
            (parent_def == enum_def && symbol.name == broken).then_some(variant_def)
        })
        .expect("the flagged row is not dropped from the variant table");
    let fine_def = resolver
        .variant_child(enum_def, fine)
        .expect("the well-formed variant resolves");

    // Fail-closed pin: the flagged row must not resolve in value position on
    // any namespace path, matching `variant_child`.
    assert_eq!(resolver.variant_child(enum_def, broken), None);
    assert_eq!(resolver.namespace_file_variant(namespace, broken), None);
    assert_eq!(
        resolver.namespace_file_type_variant(namespace, type_name, broken),
        None
    );

    // ...while the well-formed sibling still resolves on every path.
    assert_eq!(
        resolver
            .namespace_file_variant(namespace, fine)
            .map(|(def_id, _)| def_id),
        Some(fine_def)
    );
    assert_eq!(
        resolver
            .namespace_file_type_variant(namespace, type_name, fine)
            .map(|(def_id, _)| def_id),
        Some(fine_def)
    );
    let nameable = resolver.non_local_enum_variants();
    let kind = nameable
        .iter()
        .find(|(def_id, _)| *def_id == enum_def)
        .expect("the enum is a non-local enum with variant lists");
    assert!(kind.1.contains(&fine_def));
    assert!(!kind.1.contains(&broken_def));
}

/// A generic struct export installs its ordered declaration parameter names,
/// which the MIR lowering context reads back through `imported_file_structs`
/// to register `struct_type_params` for applied imported nominals.
#[test]
fn imported_generic_struct_carries_decl_param_names() {
    use crate::TypeTable;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceGenericParam, InterfaceStructExport,
    };
    use std::collections::BTreeMap;

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Box".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Box".to_owned(),
            params: vec![InterfaceGenericParam::new(
                "T",
                radix_syntax::GenericParamKind::Type,
            )],
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    let mut resolver = Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("mod".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("generic struct interface installs");

    let exported = resolver.imported_file_structs();
    assert_eq!(exported.len(), 1);
    assert_eq!(exported[0].3, vec![interner.intern("T")]);
}

#[test]
fn resolver_snapshot_round_trips_conversion_rows() {
    use crate::scope::ConversionPair;
    use radix_types::TypeId;

    let mut resolver = Resolver::new();
    let pair = ConversionPair::new(TypeId(17), TypeId(23));
    resolver
        .register_builtin_conversion(pair, Span::default())
        .expect("builtin row enrolls");
    let user_pair = ConversionPair::new(TypeId(31), TypeId(23));
    let user_fn = DefId(900);
    resolver
        .register_user_conversion(user_pair, user_fn, Span::new(4, 8))
        .expect("user row enrolls");

    let restored = radix::module::hir::resolver_snapshot::resolver_from_snapshot(
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver),
    );
    let restored_user = restored
        .conversion_row_for(TypeId(31), TypeId(23))
        .expect("user row survives the snapshot boundary");
    assert_eq!(restored_user.fn_def_id, Some(DefId(900)));
    assert!(!restored_user.builtin);

    let restored_builtin = restored
        .conversion_row_for(TypeId(17), TypeId(23))
        .expect("builtin row survives the snapshot boundary");
    assert!(restored_builtin.builtin);
    assert_eq!(restored_builtin.fn_def_id, None);

    assert!(
        restored
            .conversion_row_for(TypeId(23), TypeId(17))
            .is_none(),
        "ordered pair identity is preserved, not reversed"
    );
}

#[test]
fn conversion_registry_holds_builtin_and_user_rows_by_pair_identity() {
    use crate::scope::{ConversionPair, ConversionRow, ScopeId};
    use radix_types::TypeId;

    let mut resolver = Resolver::new();
    let pair = ConversionPair::new(TypeId(3), TypeId(9));
    resolver
        .register_builtin_conversion(pair, Span::new(1, 5))
        .expect("builtin row enrolls");
    let user_fn = resolver.fresh_def_id();
    let other = ConversionPair::new(TypeId(4), TypeId(9));
    resolver
        .register_user_conversion(other, user_fn, Span::new(6, 10))
        .expect("user row enrolls");

    let builtin = resolver.conversion_rows_for(pair);
    assert_eq!(builtin.len(), 1);
    assert!(builtin[0].builtin);
    assert_eq!(builtin[0].fn_def_id, None);
    assert_eq!(builtin[0].scope, ScopeId(0));

    let user = resolver.conversion_rows_for(other);
    assert_eq!(user.len(), 1);
    assert!(
        matches!(user[0], ConversionRow { builtin: false, fn_def_id: Some(id), .. } if id == user_fn)
    );
}

#[test]
fn conversion_registry_rejects_duplicate_pair_in_one_scope_with_both_spans() {
    use crate::scope::{ConversionPair, ConversionRowConflict};
    use radix_types::TypeId;

    let mut resolver = Resolver::new();
    let pair = ConversionPair::new(TypeId(3), TypeId(9));
    let first_fn = resolver.fresh_def_id();
    resolver
        .register_user_conversion(pair, first_fn, Span::new(1, 5))
        .expect("first row enrolls");
    let second_fn = resolver.fresh_def_id();
    let err = resolver
        .register_user_conversion(pair, second_fn, Span::new(20, 24))
        .expect_err("duplicate pair rejected");
    assert_eq!(
        err,
        ConversionRowConflict::Duplicate {
            first_span: Span::new(1, 5),
            second_span: Span::new(20, 24),
        }
    );
    assert_eq!(resolver.conversion_rows_for(pair).len(), 1);
}

#[test]
fn conversion_registry_rejects_builtin_row_shadowing_from_any_scope() {
    use crate::scope::{ConversionPair, ConversionRowConflict};
    use radix_types::TypeId;

    let mut resolver = Resolver::new();
    let pair = ConversionPair::new(TypeId(3), TypeId(9));
    resolver
        .register_builtin_conversion(pair, Span::new(2, 6))
        .expect("builtin row enrolls");

    resolver.enter_scope(ScopeKind::Function);
    let shadow_fn = resolver.fresh_def_id();
    let err = resolver
        .register_user_conversion(pair, shadow_fn, Span::new(30, 34))
        .expect_err("user row may not shadow a builtin");
    assert_eq!(
        err,
        ConversionRowConflict::BuiltinShadow {
            builtin_span: Span::new(2, 6),
            user_span: Span::new(30, 34),
        }
    );
    assert_eq!(resolver.conversion_rows_for(pair).len(), 1);
}

#[test]
fn conversion_registry_allows_same_pair_in_disjoint_scopes_and_lookup_is_scope_aware() {
    use crate::scope::ConversionPair;
    use radix_types::TypeId;

    let mut resolver = Resolver::new();
    let pair = ConversionPair::new(TypeId(3), TypeId(9));
    let global_fn = resolver.fresh_def_id();
    resolver
        .register_user_conversion(pair, global_fn, Span::new(1, 5))
        .expect("global row enrolls");

    resolver.enter_scope(ScopeKind::Function);
    let inner_fn = resolver.fresh_def_id();
    resolver
        .register_user_conversion(pair, inner_fn, Span::new(10, 14))
        .expect("inner scope owns its own row");

    let inner = resolver.conversion_row_for(pair.source, pair.destination);
    assert_eq!(inner.map(|row| row.fn_def_id), Some(Some(inner_fn)));

    resolver.exit_scope();
    let outer = resolver.conversion_row_for(pair.source, pair.destination);
    assert_eq!(outer.map(|row| row.fn_def_id), Some(Some(global_fn)));
}

#[test]
fn conversion_registry_pair_identity_is_ordered() {
    use crate::scope::ConversionPair;
    use radix_types::TypeId;

    let forward = ConversionPair::new(TypeId(3), TypeId(9));
    let backward = ConversionPair::new(TypeId(9), TypeId(3));
    assert_ne!(forward, backward);
}

#[test]
fn conversion_registry_rejects_duplicate_builtin_pair() {
    use crate::scope::{ConversionPair, ConversionRowConflict};
    use radix_types::TypeId;

    let mut resolver = Resolver::new();
    let pair = ConversionPair::new(TypeId(3), TypeId(9));
    resolver
        .register_builtin_conversion(pair, Span::new(1, 5))
        .expect("first builtin enrolls");
    assert_eq!(
        resolver.register_builtin_conversion(pair, Span::new(9, 13)),
        Err(ConversionRowConflict::Duplicate {
            first_span: Span::new(1, 5),
            second_span: Span::new(9, 13),
        })
    );
}

#[test]
fn resolver_snapshot_orders_import_state_independently_of_insertion_order() {
    use radix_hir_fhir::artifact::{
        ConstValueWire, ConversionRowSnapshot, DeviceBodyChannelWire, DeviceContractWire,
        DeviceRoleWire, DeviceVisibilityWire, EligibilityContractWire, EligibilityProofWire,
        EnumVariantSnapshot, FileExportSnapshot, FileInterfaceSnapshot,
        InterfaceLibraryIdentityWire, NominalKind, StructFieldSnapshot, StructMethodSnapshot,
        UnavailableWire,
    };
    use radix_types::{FuncSig, TypeId};

    fn resolver_with_order(reversed: bool) -> Resolver {
        let sig = |ret| FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret: TypeId(ret),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        let field = |name, ty| StructFieldSnapshot {
            name: LexSymbol(name),
            ty: TypeId(ty),
            optional: false,
            required: true,
            modifier: None,
            visibility: radix_syntax::MemberVisibility::Public,
            init: None,
        };
        let unavailable = |reason: &str| {
            vec![UnavailableWire {
                target: None,
                reason: Some(reason.to_owned()),
            }]
        };
        let mut snapshot =
            radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new());
        snapshot.namespace_exports = vec![
            (LexSymbol(8), vec![LexSymbol(4), LexSymbol(2)]),
            (LexSymbol(3), vec![LexSymbol(9), LexSymbol(1)]),
        ];
        let interface = FileInterfaceSnapshot {
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
            eligibility_contracts: vec![
                (
                    LexSymbol(20),
                    EligibilityContractWire {
                        proof: EligibilityProofWire::ScalarF32V1,
                        body: DeviceBodyChannelWire::Source,
                    },
                ),
                (
                    LexSymbol(21),
                    EligibilityContractWire {
                        proof: EligibilityProofWire::ScalarF32V1,
                        body: DeviceBodyChannelWire::Source,
                    },
                ),
            ],
            device_contracts: vec![
                (
                    LexSymbol(20),
                    DeviceContractWire {
                        role: DeviceRoleWire::Kernel,
                        visibility: DeviceVisibilityWire::Public,
                        body: DeviceBodyChannelWire::Source,
                    },
                ),
                (
                    LexSymbol(21),
                    DeviceContractWire {
                        role: DeviceRoleWire::Kernel,
                        visibility: DeviceVisibilityWire::Private,
                        body: DeviceBodyChannelWire::Missing,
                    },
                ),
            ],
            exports: vec![
                (LexSymbol(20), FileExportSnapshot::Function(sig(1))),
                (LexSymbol(21), FileExportSnapshot::Function(sig(2))),
                (
                    LexSymbol(22),
                    FileExportSnapshot::Struct {
                        def_id: DefId(22),
                        ty: TypeId(22),
                        type_params: vec![LexSymbol(30), LexSymbol(31)],
                        fields: vec![field(32, 3), field(33, 4)],
                        methods: vec![
                            StructMethodSnapshot {
                                def_id: DefId(34),
                                name: LexSymbol(35),
                                surface_name: LexSymbol(36),
                                sig: sig(5),
                                visibility: radix_syntax::MemberVisibility::Public,
                                unavailable: unavailable("first method"),
                            },
                            StructMethodSnapshot {
                                def_id: DefId(37),
                                name: LexSymbol(38),
                                surface_name: LexSymbol(39),
                                sig: sig(6),
                                visibility: radix_syntax::MemberVisibility::Public,
                                unavailable: Vec::new(),
                            },
                        ],
                        is_json: true,
                        implements: Vec::new(),
                    },
                ),
                (
                    LexSymbol(23),
                    FileExportSnapshot::Enum {
                        def_id: DefId(23),
                        ty: TypeId(23),
                        variants: vec![
                            EnumVariantSnapshot {
                                def_id: DefId(40),
                                name: LexSymbol(41),
                                fields: vec![field(42, 7), field(43, 8)],
                                payload_unresolved: false,
                            },
                            EnumVariantSnapshot {
                                def_id: DefId(44),
                                name: LexSymbol(45),
                                fields: vec![field(46, 9)],
                                payload_unresolved: true,
                            },
                        ],
                        shared_fields: vec![field(47, 10), field(48, 11)],
                    },
                ),
            ],
            unavailable: vec![
                (LexSymbol(20), unavailable("first gate")),
                (LexSymbol(21), unavailable("second gate")),
            ],
            const_values: vec![
                (LexSymbol(50), ConstValueWire::Int { high: 0, low: 17 }),
                (LexSymbol(51), ConstValueWire::Text("value".to_owned())),
            ],
            const_members: vec![LexSymbol(50), LexSymbol(51)],
            canonical_exports: vec![
                (LexSymbol(60), LexSymbol(20)),
                (LexSymbol(61), LexSymbol(21)),
            ],
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "provider".to_owned(),
                package: Some("package".to_owned()),
                module_path: vec!["module".to_owned()],
            }),
        };
        snapshot.file_interfaces =
            vec![(LexSymbol(8), interface.clone()), (LexSymbol(3), interface)];
        snapshot.used_namespaces = vec![LexSymbol(8), LexSymbol(3), LexSymbol(5)];
        snapshot.imported_nominal_types = vec![
            ((NominalKind::Interface, LexSymbol(7)), TypeId(17)),
            ((NominalKind::Struct, LexSymbol(9)), TypeId(19)),
            ((NominalKind::Enum, LexSymbol(2)), TypeId(12)),
        ];
        snapshot.ambiguous_imported_nominal_types = vec![
            (NominalKind::Interface, LexSymbol(7)),
            (NominalKind::Struct, LexSymbol(9)),
            (NominalKind::Enum, LexSymbol(2)),
        ];
        snapshot.conversion_rows = vec![
            ConversionRowSnapshot {
                source: TypeId(5),
                destination: TypeId(8),
                fn_def_id: Some(DefId(70)),
                span: Span::new(20, 24),
                builtin: false,
            },
            ConversionRowSnapshot {
                source: TypeId(5),
                destination: TypeId(8),
                fn_def_id: Some(DefId(70)),
                span: Span::new(2, 6),
                builtin: false,
            },
            ConversionRowSnapshot {
                source: TypeId(4),
                destination: TypeId(9),
                fn_def_id: None,
                span: Span::new(10, 14),
                builtin: true,
            },
        ];
        snapshot.module_bindings = vec![(DefId(80), LexSymbol(2)), (DefId(12), LexSymbol(7))];

        if reversed {
            snapshot.namespace_exports.reverse();
            for (_, members) in &mut snapshot.namespace_exports {
                members.reverse();
            }
            snapshot.file_interfaces.reverse();
            for (_, interface) in &mut snapshot.file_interfaces {
                interface.eligibility_contracts.reverse();
                interface.device_contracts.reverse();
                interface.exports.reverse();
                interface.unavailable.reverse();
                interface.const_values.reverse();
                interface.const_members.reverse();
                interface.canonical_exports.reverse();
            }
            snapshot.used_namespaces.reverse();
            snapshot.imported_nominal_types.reverse();
            snapshot.ambiguous_imported_nominal_types.reverse();
            snapshot.conversion_rows.reverse();
            snapshot.module_bindings.reverse();
        }
        radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot)
    }

    let forward =
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver_with_order(false));
    let reversed =
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver_with_order(true));
    assert_eq!(forward, reversed);

    // Pin the wire order as well as equality: a missing sort can otherwise go
    // unnoticed when two hash-table layouts happen to iterate alike.
    assert_eq!(
        forward
            .namespace_exports
            .iter()
            .map(|(namespace, _)| *namespace)
            .collect::<Vec<_>>(),
        [LexSymbol(3), LexSymbol(8)]
    );
    assert_eq!(forward.namespace_exports[0].1, [LexSymbol(1), LexSymbol(9)]);
    assert_eq!(forward.namespace_exports[1].1, [LexSymbol(2), LexSymbol(4)]);
    assert_eq!(
        forward
            .file_interfaces
            .iter()
            .map(|(namespace, _)| *namespace)
            .collect::<Vec<_>>(),
        [LexSymbol(3), LexSymbol(8)]
    );
    assert_eq!(
        forward.used_namespaces,
        [LexSymbol(3), LexSymbol(5), LexSymbol(8)]
    );
    assert_eq!(
        forward.imported_nominal_types,
        [
            ((NominalKind::Struct, LexSymbol(9)), TypeId(19)),
            ((NominalKind::Enum, LexSymbol(2)), TypeId(12)),
            ((NominalKind::Interface, LexSymbol(7)), TypeId(17)),
        ]
    );
    assert_eq!(
        forward.ambiguous_imported_nominal_types,
        [
            (NominalKind::Struct, LexSymbol(9)),
            (NominalKind::Enum, LexSymbol(2)),
            (NominalKind::Interface, LexSymbol(7)),
        ]
    );
    assert_eq!(
        forward
            .conversion_rows
            .iter()
            .map(|row| (row.destination, row.source, row.span.start))
            .collect::<Vec<_>>(),
        [
            (TypeId(8), TypeId(5), 2),
            (TypeId(8), TypeId(5), 20),
            (TypeId(9), TypeId(4), 10),
        ]
    );
    assert_eq!(
        forward.module_bindings,
        [(DefId(12), LexSymbol(7)), (DefId(80), LexSymbol(2))]
    );

    let interface = &forward.file_interfaces[0].1;
    assert_eq!(
        interface
            .eligibility_contracts
            .iter()
            .map(|(member, _)| *member)
            .collect::<Vec<_>>(),
        [LexSymbol(20), LexSymbol(21)]
    );
    assert_eq!(
        interface
            .device_contracts
            .iter()
            .map(|(member, _)| *member)
            .collect::<Vec<_>>(),
        [LexSymbol(20), LexSymbol(21)]
    );
    assert_eq!(
        interface
            .exports
            .iter()
            .map(|(member, _)| *member)
            .collect::<Vec<_>>(),
        [LexSymbol(20), LexSymbol(21), LexSymbol(22), LexSymbol(23)]
    );
    assert_eq!(
        interface
            .unavailable
            .iter()
            .map(|(member, _)| *member)
            .collect::<Vec<_>>(),
        [LexSymbol(20), LexSymbol(21)]
    );
    assert_eq!(
        interface
            .const_values
            .iter()
            .map(|(member, _)| *member)
            .collect::<Vec<_>>(),
        [LexSymbol(50), LexSymbol(51)]
    );
    assert_eq!(interface.const_members, [LexSymbol(50), LexSymbol(51)]);
    assert_eq!(
        interface.canonical_exports.to_vec(),
        [
            (LexSymbol(60), LexSymbol(20)),
            (LexSymbol(61), LexSymbol(21))
        ]
    );
    let FileExportSnapshot::Struct {
        type_params,
        fields,
        methods,
        ..
    } = &interface.exports[2].1
    else {
        panic!("expected struct fixture");
    };
    assert_eq!(type_params, &[LexSymbol(30), LexSymbol(31)]);
    assert_eq!(
        fields.iter().map(|field| field.name).collect::<Vec<_>>(),
        [LexSymbol(32), LexSymbol(33)]
    );
    assert_eq!(
        methods.iter().map(|method| method.name).collect::<Vec<_>>(),
        [LexSymbol(35), LexSymbol(38)]
    );

    let FileExportSnapshot::Enum {
        variants,
        shared_fields,
        ..
    } = &interface.exports[3].1
    else {
        panic!("expected enum fixture");
    };
    assert_eq!(
        variants
            .iter()
            .map(|variant| variant.name)
            .collect::<Vec<_>>(),
        [LexSymbol(41), LexSymbol(45)]
    );
    assert_eq!(
        variants[0]
            .fields
            .iter()
            .map(|field| field.name)
            .collect::<Vec<_>>(),
        [LexSymbol(42), LexSymbol(43)]
    );
    assert_eq!(
        shared_fields
            .iter()
            .map(|field| field.name)
            .collect::<Vec<_>>(),
        [LexSymbol(47), LexSymbol(48)]
    );
}

#[test]
fn resolver_snapshot_round_trips_imported_json_opt_in() {
    use radix_hir_fhir::artifact::{FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot};
    use radix_types::TypeId;

    let snapshot = ResolverSnapshot {
        file_interfaces: vec![(
            LexSymbol(0),
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![(
                    LexSymbol(1),
                    FileExportSnapshot::Struct {
                        def_id: DefId(7),
                        ty: TypeId(8),
                        type_params: Vec::new(),
                        fields: Vec::new(),
                        methods: Vec::new(),
                        is_json: true,
                        implements: Vec::new(),
                    },
                )],
                unavailable: Vec::new(),
                const_values: Vec::new(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
            },
        )],
        ..radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new())
    };
    let resolver = radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot);
    assert_eq!(
        resolver.imported_json_structs().collect::<Vec<_>>(),
        vec![DefId(7)]
    );
    let restored = radix::module::hir::resolver_snapshot::resolver_from_snapshot(
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver),
    );
    assert_eq!(
        restored.imported_json_structs().collect::<Vec<_>>(),
        vec![DefId(7)]
    );
}

#[test]
fn resolver_snapshot_round_trips_unimplemented_gates_for_functions_and_methods() {
    use radix_hir_fhir::artifact::{
        FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot, StructMethodSnapshot,
        UnavailableWire,
    };
    use radix_types::{FuncSig, TypeId};

    let namespace = LexSymbol(0);
    let function = LexSymbol(1);
    let genus = LexSymbol(2);
    let method = LexSymbol(3);
    let sig = FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret: TypeId(8),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let gate = || {
        vec![UnavailableWire {
            target: None,
            reason: Some("pending host dispatch".to_owned()),
        }]
    };
    let snapshot = ResolverSnapshot {
        file_interfaces: vec![(
            namespace,
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![
                    (
                        function,
                        FileExportSnapshot::Function(FuncSig {
                            is_static: true,
                            ..sig.clone()
                        }),
                    ),
                    (
                        genus,
                        FileExportSnapshot::Struct {
                            def_id: DefId(7),
                            ty: TypeId(8),
                            type_params: Vec::new(),
                            fields: Vec::new(),
                            methods: vec![StructMethodSnapshot {
                                def_id: DefId(9),
                                name: method,
                                surface_name: method,
                                sig,
                                visibility: radix_syntax::MemberVisibility::Public,
                                unavailable: gate(),
                            }],
                            is_json: false,
                            implements: Vec::new(),
                        },
                    ),
                ],
                unavailable: vec![(function, gate())],
                const_values: Vec::new(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
            },
        )],
        ..radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new())
    };
    let resolver = radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot);
    let structs = resolver.imported_file_structs();
    assert_eq!(structs[0].2[0].mutates_receiver, None);

    let function_gates = resolver
        .namespace_file_unavailable(namespace, function)
        .expect("nondum free-function gate survives from_snapshot");
    assert_eq!(function_gates.len(), 1);
    assert_eq!(
        function_gates[0].reason.as_deref(),
        Some("pending host dispatch")
    );
    let again = radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver);
    let function_sig = again.file_interfaces[0]
        .1
        .exports
        .iter()
        .find_map(|(member, export)| match export {
            FileExportSnapshot::Function(sig) if *member == function => Some(sig),
            _ => None,
        })
        .expect("function export restored");
    assert!(function_sig.is_static);
    let genus_export = again.file_interfaces[0]
        .1
        .exports
        .iter()
        .find_map(|(member, export)| match export {
            FileExportSnapshot::Struct { methods, .. } if *member == genus => Some(methods),
            _ => None,
        })
        .expect("struct export restored");
    assert_eq!(genus_export[0].unavailable, gate());
    assert!(!genus_export[0].sig.is_static);
    assert_eq!(
        again.file_interfaces[0].1.unavailable,
        vec![(function, gate())]
    );
}

#[test]
fn resolver_snapshot_round_trips_const_values() {
    use crate::file_interface::InterfaceConstValue;
    use radix_hir_fhir::artifact::{
        ConstValueWire, FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot,
    };
    use radix_types::TypeId;

    let namespace = LexSymbol(0);
    let members = [
        LexSymbol(1),
        LexSymbol(2),
        LexSymbol(3),
        LexSymbol(4),
        LexSymbol(5),
    ];
    let values = vec![
        (
            members[0],
            ConstValueWire::Int {
                high: -1,
                low: u64::MAX - 6,
            },
        ),
        (members[1], ConstValueWire::Float(2.5)),
        (members[2], ConstValueWire::Bool(true)),
        (members[3], ConstValueWire::Text("salve".to_owned())),
        (
            members[4],
            ConstValueWire::List(vec![
                ConstValueWire::Int {
                    high: i64::MAX,
                    low: u64::MAX,
                },
                ConstValueWire::Text("x".to_owned()),
            ]),
        ),
    ];
    let snapshot = ResolverSnapshot {
        file_interfaces: vec![(
            namespace,
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: members
                    .iter()
                    .map(|&member| {
                        (
                            member,
                            FileExportSnapshot::Type {
                                ty: TypeId(8),
                                def_id: None,
                            },
                        )
                    })
                    .collect(),
                unavailable: Vec::new(),
                const_values: values.clone(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
            },
        )],
        ..radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new())
    };
    let resolver = radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot);

    assert_eq!(
        resolver.namespace_file_const_value_canonical(namespace, members[0]),
        Some(&InterfaceConstValue::Int(-7))
    );
    assert_eq!(
        resolver.namespace_file_const_value_canonical(namespace, members[4]),
        Some(&InterfaceConstValue::List(vec![
            InterfaceConstValue::Int(i128::from(i64::MAX) << 64 | i128::from(u64::MAX)),
            InterfaceConstValue::Text("x".to_owned()),
        ]))
    );
    assert_eq!(
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver).file_interfaces[0]
            .1
            .const_values,
        values
    );
}

/// A restored interface must keep two facts the FHIR wire snapshot started
/// carrying in schema v63: which exports are constants (a const export rides
/// a `Type` payload, so the set is the only const/type discriminator), and
/// the canonical-to-projected export key map a locale-projected library
/// interface resolves canonical member names through. Both are what the Go
/// selective-import seam reads (`namespace_file_const`, canonical function
/// lookup); losing either misclassifies or drops the binding.
#[test]
fn resolver_snapshot_round_trips_const_members_and_canonical_exports() {
    use radix_hir_fhir::artifact::{FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot};
    use radix_types::{FuncSig, TypeId};

    let namespace = LexSymbol(0);
    let base = LexSymbol(1); // canonical const member, exported under its own name
    let write_partial = LexSymbol(2); // canonical function member
    let scribe = LexSymbol(3); // projected (surface) spelling of `write_partial`
    let sig = FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret: TypeId(8),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let snapshot = ResolverSnapshot {
        file_interfaces: vec![(
            namespace,
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![
                    (
                        base,
                        FileExportSnapshot::Type {
                            ty: TypeId(8),
                            def_id: None,
                        },
                    ),
                    (scribe, FileExportSnapshot::Function(sig)),
                ],
                unavailable: Vec::new(),
                const_values: Vec::new(),
                const_members: vec![base],
                canonical_exports: vec![(write_partial, scribe)],
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
            },
        )],
        ..radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new())
    };
    let resolver = radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot);

    // The const member resolves as a const, not as a bare type export.
    assert_eq!(
        resolver.namespace_file_const(namespace, base),
        Some(TypeId(8))
    );
    assert_eq!(resolver.namespace_file_const(namespace, scribe), None);
    // The canonical function name resolves through its projected export key.
    assert!(
        resolver
            .namespace_file_function(namespace, write_partial)
            .is_some(),
        "canonical member must resolve through the projected export key"
    );
    assert!(
        resolver
            .namespace_file_function(namespace, scribe)
            .is_some()
    );

    // And the facts re-serialize: a second-generation artifact carries them too.
    let again = radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver);
    assert_eq!(again.file_interfaces[0].1.const_members, vec![base]);
    assert_eq!(
        again.file_interfaces[0].1.canonical_exports,
        vec![(write_partial, scribe)]
    );
}

#[test]
fn resolver_snapshot_round_trips_struct_field_initializers() {
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    use radix_hir_fhir::artifact::{
        FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot, StructFieldSnapshot,
    };
    use radix_types::TypeId;

    let namespace = LexSymbol(0);
    let genus = LexSymbol(1);
    let limit = LexSymbol(2);
    let init = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
        ty: Some(TypeId(3)),
        span: Span::default(),
    };
    let snapshot = ResolverSnapshot {
        file_interfaces: vec![(
            namespace,
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![(
                    genus,
                    FileExportSnapshot::Struct {
                        def_id: DefId(7),
                        ty: TypeId(8),
                        type_params: vec![genus],
                        fields: vec![StructFieldSnapshot {
                            name: limit,
                            ty: TypeId(3),
                            optional: false,
                            required: false,
                            modifier: Some(radix_syntax::FieldModifier::Const),
                            visibility: radix_syntax::MemberVisibility::Public,
                            init: Some(init.clone()),
                        }],
                        methods: Vec::new(),
                        is_json: false,
                        implements: Vec::new(),
                    },
                )],
                unavailable: Vec::new(),
                const_values: Vec::new(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
            },
        )],
        ..radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new())
    };
    let resolver = radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot);

    let structs = resolver.imported_file_structs();
    assert_eq!(structs[0].1[0].init, Some(init.clone()));
    assert_eq!(structs[0].3, vec![genus]);
    let again = radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver);
    let FileExportSnapshot::Struct {
        fields,
        type_params,
        ..
    } = &again.file_interfaces[0].1.exports[0].1
    else {
        panic!("struct export restored");
    };
    assert_eq!(fields[0].init, Some(init));
    assert_eq!(type_params, &vec![genus]);
}

/// A-189: an imported enum's consumer-side variant rows (`imported_enum_variants`)
/// and `@ commune` shared fields (`commune_fields`) must survive the FHIR
/// snapshot boundary, so a scope rebuilt from a snapshot matches the scope that
/// produced it.
///
/// The enum export retains the consumer-local variant identities, payload fields, and commune
/// fields so reconstruction can restore both source-emission spellings and MIR lowering metadata.
#[test]
fn resolver_snapshot_round_trips_imported_enum_variants_and_shared_fields() {
    use crate::TypeTable;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceEnumVariant, InterfaceNominalExport,
        InterfaceStructField, InterfaceTypeSnapshot,
    };
    use std::collections::BTreeMap;

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Kind".to_owned(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            name: "Kind".to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            shared_fields: vec![InterfaceStructField {
                name: "message".to_owned(),
                ty: InterfaceTypeSnapshot::Primitive(crate::Primitive::String),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            radix_contract: None,
            variants: vec![
                InterfaceEnumVariant {
                    name: "Fine".to_owned(),
                    fields: Vec::new(),
                },
                InterfaceEnumVariant {
                    name: "Sized".to_owned(),
                    fields: vec![InterfaceStructField {
                        name: "payload".to_owned(),
                        ty: InterfaceTypeSnapshot::Primitive(crate::Primitive::Int),
                        optional: false,
                        required: true,
                        default: None,
                        modifier: None,
                        visibility: radix_syntax::MemberVisibility::Public,
                    }],
                },
            ],
        }),
    });

    let mut resolver = Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("mod".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("enum interface installs");

    let fine = interner.intern("Fine");
    let sized = interner.intern("Sized");
    let message = interner.intern("message");

    // Live install: both tables are populated for the enum.
    let live_enums = resolver.imported_file_enums();
    assert_eq!(
        live_enums.len(),
        1,
        "live install keeps the enum's variant rows"
    );
    let (enum_def, _, live_variants) = &live_enums[0];
    assert_eq!(live_variants.len(), 2, "both variants install");
    assert_eq!(live_variants[0].name, fine);
    assert_eq!(live_variants[1].name, sized);
    assert_eq!(live_variants[1].fields.len(), 1, "variant payload remaps");
    assert!(!live_variants[1].payload_unresolved);
    let live_commune = resolver.commune_fields(*enum_def);
    assert_eq!(
        live_commune.len(),
        1,
        "live install keeps the commune region"
    );
    assert_eq!(live_commune[0].name, message);

    // Round trip through the FHIR snapshot.
    let restored = radix::module::hir::resolver_snapshot::resolver_from_snapshot(
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver),
    );
    let restored_enums = restored.imported_file_enums();
    assert_eq!(
        restored_enums.len(),
        live_enums.len(),
        "A-189 half 1: imported_enum_variants survive the snapshot boundary"
    );
    let restored_commune = restored.commune_fields(*enum_def);
    assert_eq!(
        restored_commune.len(),
        live_commune.len(),
        "A-189 half 2: commune_fields survive the snapshot boundary"
    );
    if let Some(field) = restored_commune.first() {
        assert_eq!(field.name, live_commune[0].name);
        assert_eq!(field.ty, live_commune[0].ty);
    }
    if let Some((_, _, restored_variants)) = restored_enums.first() {
        let live_names: Vec<_> = live_variants.iter().map(|v| (v.def_id, v.name)).collect();
        let restored_names: Vec<_> = restored_variants
            .iter()
            .map(|v| (v.def_id, v.name))
            .collect();
        assert_eq!(restored_names, live_names);
        assert_eq!(
            restored_variants[1].fields.len(),
            live_variants[1].fields.len(),
            "variant payload fields survive"
        );
    }
}

/// Producer-shaped interface exporting the given enums (name, variants) and
/// primitive-bodied type aliases. Aliases install as `Type` exports without a
/// definition identity, so they are not enums.
fn imported_enums_and_aliases(
    enums: &[(&str, &[&str])],
    aliases: &[&str],
) -> crate::file_interface::FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceAliasExport, InterfaceEnumVariant,
        InterfaceNominalExport, InterfaceTypeSnapshot,
    };

    let mut interface = FileInterface::new();
    for alias in aliases {
        interface.insert(FileExport {
            name: (*alias).to_owned(),
            kind: FileExportKind::TypeAlias(InterfaceAliasExport {
                name: (*alias).to_owned(),
                params: Vec::new(),
                body: InterfaceTypeSnapshot::Primitive(crate::Primitive::Int),
            }),
        });
    }
    for (name, variants) in enums {
        interface.insert(FileExport {
            name: (*name).to_owned(),
            kind: FileExportKind::Enum(InterfaceNominalExport {
                name: (*name).to_owned(),
                params: Vec::new(),
                methods: Vec::new(),
                shared_fields: Vec::new(),
                radix_contract: None,
                variants: variants
                    .iter()
                    .map(|variant| InterfaceEnumVariant {
                        name: (*variant).to_owned(),
                        fields: Vec::new(),
                    })
                    .collect(),
            }),
        });
    }
    interface
}

fn install_namespace(
    interface: crate::file_interface::FileInterface,
) -> (Resolver, radix_lexer::Interner) {
    use crate::TypeTable;
    use std::collections::BTreeMap;

    let mut resolver = Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("lib".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("interface installs");
    (resolver, interner)
}

/// A bare `lib.X` naming a variant of two exported enums must not bind to
/// whichever enum the export table happens to yield first.
#[test]
fn namespace_variant_shared_across_enums_fails_closed() {
    let (resolver, mut interner) = install_namespace(imported_enums_and_aliases(
        &[("Alpha", &["X", "Y"]), ("Beta", &["X", "Z"])],
        &[],
    ));
    let namespace = interner.intern("lib");
    let shared = interner.intern("X");
    let alpha_only = interner.intern("Y");
    let beta_only = interner.intern("Z");

    assert_eq!(resolver.namespace_file_variant(namespace, shared), None);
    assert!(
        resolver
            .namespace_file_variant(namespace, alpha_only)
            .is_some()
    );
    assert!(
        resolver
            .namespace_file_variant(namespace, beta_only)
            .is_some()
    );
}

/// A non-enum `Type` export (an alias carries no definition identity) must
/// not end the scan before the namespace's enums are reached.
#[test]
fn namespace_variant_scan_skips_non_enum_type_exports() {
    let (resolver, mut interner) = install_namespace(imported_enums_and_aliases(
        &[("Alpha", &["X", "Y"])],
        &["First", "Second", "Third"],
    ));
    let namespace = interner.intern("lib");
    let variant = interner.intern("X");

    assert!(
        resolver
            .namespace_file_variant(namespace, variant)
            .is_some(),
        "an alias export must not hide the enum's variant"
    );
}

/// An imported function's and method's declared `axis` markers survive the
/// file-interface install and are readable by the canonical accessors
/// (polish A-202). The echo rule reads these at every imported call site.
#[test]
fn imported_axis_markers_round_trip_through_the_resolver() {
    use crate::Primitive;
    use crate::SemanticParamMode;
    use crate::TypeTable;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
        InterfaceParam, InterfaceStructExport, InterfaceTypeSnapshot,
    };
    use std::collections::BTreeMap;

    let number = || InterfaceTypeSnapshot::Primitive(Primitive::Int);
    let param = |axis| InterfaceParam {
        ty: number(),
        mode: SemanticParamMode::Owned,
        optional: false,
        sponte: false,
        axis,
        has_default: false,
    };
    let callable = |params| InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params,
        ret: Box::new(number()),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "rows".to_owned(),
        kind: FileExportKind::Function(callable(vec![param(true), param(false)])),
    });
    interface.insert(FileExport {
        name: "Row".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Row".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "rows".to_owned(),
                callable: callable(vec![param(true)]),
                visibility: radix_syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });

    let mut resolver = Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("lib".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("axis interface installs");

    let namespace = interner.intern("lib");
    let rows = interner.intern("rows");
    assert_eq!(
        resolver.namespace_file_axis_params_canonical(namespace, rows),
        Some(&[true, false][..]),
        "imported function axis flags stay on the exported parameter records"
    );

    let exported = resolver.imported_file_structs();
    assert_eq!(exported.len(), 1);
    let methods = &exported[0].2;
    assert_eq!(methods.len(), 1);
    assert_eq!(methods[0].mutates_receiver, Some(false));
    assert_eq!(
        methods[0].axis,
        vec![true],
        "imported method axis flags stay on the imported method record"
    );
}

#[test]
fn resolver_snapshot_round_trips_complete_library_identity() {
    use radix_hir_fhir::{FileInterfaceSnapshot, InterfaceLibraryIdentityWire};
    let namespace = LexSymbol(2);
    let identity = InterfaceLibraryIdentityWire {
        provider: "norma".to_owned(),
        package: Some("faber-standard-library".to_owned()),
        module_path: vec!["collections".to_owned(), "map".to_owned()],
    };
    let mut snapshot =
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new());
    snapshot.file_interfaces.push((
        namespace,
        FileInterfaceSnapshot {
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: Vec::new(),
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(identity.clone()),
        },
    ));

    let restored = radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot);
    let got = restored
        .namespace_file_identity(namespace)
        .expect("restored module keeps its library identity");
    assert_eq!(got.provider, identity.provider);
    assert_eq!(got.package, identity.package);
    assert_eq!(got.module_path, identity.module_path);
    assert_eq!(
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&restored)
            .file_interfaces
            .into_iter()
            .find(|(path, _)| *path == namespace)
            .and_then(|(_, interface)| interface.identity),
        Some(identity)
    );
}

#[test]
fn resolver_snapshots_preserve_compiled_device_mode_and_portable_source() {
    use radix_hir_fhir::{
        DeviceBodyChannelWire, DeviceContractWire, DeviceRoleWire, DeviceVisibilityWire,
        FileInterfaceSnapshot,
    };
    use radix_types::DeviceMode;
    for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
        let mut snapshot =
            radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new());
        snapshot.file_interfaces.push((
            LexSymbol(2),
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                exports: Vec::new(),
                unavailable: Vec::new(),
                const_values: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: vec![
                    (
                        LexSymbol(4),
                        DeviceContractWire {
                            role: DeviceRoleWire::Kernel,
                            visibility: DeviceVisibilityWire::Private,
                            body: DeviceBodyChannelWire::Canonical {
                                template: vec![1, 2, 3],
                                device_mode: mode,
                            },
                        },
                    ),
                    (
                        LexSymbol(3),
                        DeviceContractWire {
                            role: DeviceRoleWire::Kernel,
                            visibility: DeviceVisibilityWire::Public,
                            body: DeviceBodyChannelWire::Source,
                        },
                    ),
                ],
            },
        ));
        let resolver = radix::module::hir::resolver_snapshot::resolver_from_snapshot(snapshot);
        assert!(resolver.incompatible_device_body_modes(mode).is_empty());
        let other = if mode == DeviceMode::Explicit {
            DeviceMode::Eligible
        } else {
            DeviceMode::Explicit
        };
        assert_eq!(
            resolver.incompatible_device_body_modes(other),
            vec![(LexSymbol(2), LexSymbol(4), mode)]
        );
        let restored = radix::module::hir::resolver_snapshot::resolver_from_snapshot(
            radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver),
        );
        assert_eq!(
            restored.incompatible_device_body_modes(other),
            vec![(LexSymbol(2), LexSymbol(4), mode)]
        );
        assert_eq!(
            radix::module::hir::resolver_snapshot::resolver_to_snapshot(&restored),
            radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver)
        );
    }
}

#[test]
fn ordinary_eligibility_contract_survives_resolver_snapshot() {
    use radix_hir_fhir::{
        DeviceBodyChannelWire, EligibilityContractWire, EligibilityProofWire, FileInterfaceSnapshot,
    };
    let mut snapshot =
        radix::module::hir::resolver_snapshot::resolver_to_snapshot(&Resolver::new());
    snapshot.file_interfaces.push((
        LexSymbol(2),
        FileInterfaceSnapshot {
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            exports: Vec::new(),
            unavailable: Vec::new(),
            const_values: Vec::new(),
            device_contracts: Vec::new(),
            eligibility_contracts: vec![(
                LexSymbol(3),
                EligibilityContractWire {
                    proof: EligibilityProofWire::ScalarF32V1,
                    body: DeviceBodyChannelWire::Source,
                },
            )],
        },
    ));
    for proof in [
        EligibilityProofWire::ScalarF32V1,
        EligibilityProofWire::PureStaticV1,
    ] {
        let mut input = snapshot.clone();
        input.file_interfaces[0].1.eligibility_contracts[0].1.proof = proof;
        let resolver = radix::module::hir::resolver_snapshot::resolver_from_snapshot(input);
        let roundtrip = radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver);
        assert_eq!(
            roundtrip.file_interfaces[0].1.eligibility_contracts[0]
                .1
                .proof,
            proof
        );
        assert!(roundtrip.file_interfaces[0].1.device_contracts.is_empty());
    }
}

#[test]
fn imported_constant_text_payloads_are_interned_raw() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceConstValue, InterfaceTypeSnapshot,
    };
    use crate::types::{Primitive, TypeTable};
    use radix_lexer::Interner;
    use std::collections::BTreeMap;

    let namespace = "constantia";
    let member = "LABEL";
    let payload = "½ x² …";
    let interfaces = BTreeMap::from([(
        namespace.to_owned(),
        FileInterface {
            device_source_bodies: None,
            source_alias_key: None,
            identity: None,
            exports: BTreeMap::from([(
                member.to_owned(),
                FileExport {
                    name: member.to_owned(),
                    kind: FileExportKind::Const(
                        InterfaceTypeSnapshot::Primitive(Primitive::String),
                        Some(InterfaceConstValue::Text(payload.to_owned())),
                    ),
                },
            )]),
            unavailable: BTreeMap::new(),
            routes: BTreeMap::new(),
            assoc_size_requirements: Default::default(),
            assoc_size_supplies: Default::default(),
            field_walk_templates: Default::default(),
            air_callables: Default::default(),
            comparable_type_params: Default::default(),
            function_param_names: Default::default(),
            unbound_size_params: Default::default(),
            word_policy_params: Default::default(),
            shader_contract_roles: Default::default(),
            module_deprecation: None,
            deprecated: BTreeMap::new(),
            deprecated_members: BTreeMap::new(),
        },
    )]);
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();

    resolver
        .set_file_interfaces_from_snapshots(&interfaces, &mut interner, &mut types)
        .expect("text constant interface installs");

    let symbol = interner
        .lookup(payload)
        .expect("raw imported payload is interned");
    assert_eq!(interner.resolve(symbol), payload);
    assert!(
        interner.lookup("1⁄2 x2 ...").is_none(),
        "payload must not be identifier-normalized"
    );
    let namespace_symbol = interner.intern(namespace);
    let member_symbol = interner.intern(member);
    assert_eq!(
        resolver.namespace_file_const_value_canonical(namespace_symbol, member_symbol),
        Some(&InterfaceConstValue::Text(payload.to_owned()))
    );
}

#[test]
fn assoc_size_supply_rows_are_scoped_to_owner_and_survive_clone() {
    use crate::scope::{AssocSizeSupply, AssocSizeSupplyRow};

    let mut interner = radix_lexer::Interner::new();
    let n = interner.intern("N");
    let m = interner.intern("M");
    let owner = DefId(100);
    let other = DefId(101);
    let literal = AssocSizeSupplyRow {
        name: n,
        supply: AssocSizeSupply::Literal(4),
        span: Span::new(1, 2),
    };
    let forwarded = AssocSizeSupplyRow {
        name: n,
        supply: AssocSizeSupply::ParamRef(m),
        span: Span::new(3, 4),
    };
    let mut resolver = Resolver::new();
    assert!(resolver.assoc_size_supplies(owner).unwrap().is_empty());
    resolver.record_assoc_size_supply(owner, literal);
    resolver.record_assoc_size_supply(other, forwarded);
    resolver.record_assoc_size_supply(owner, forwarded);
    let cloned = resolver.clone();
    assert_eq!(
        cloned.assoc_size_supplies(owner),
        Some(&[literal, forwarded][..])
    );
    assert_eq!(cloned.assoc_size_supplies(other), Some(&[forwarded][..]));
    assert!(cloned.assoc_size_supplies(DefId(102)).unwrap().is_empty());
}
