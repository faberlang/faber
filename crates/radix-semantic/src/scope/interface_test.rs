//! Companion unit tests for [`super::Resolver`] portable file-interface installation and spellings.

use super::*;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceAliasExport, InterfaceCallable,
    InterfaceCallableParam, InterfaceConstValue, InterfaceEnumVariant, InterfaceGenericParam,
    InterfaceLibraryIdentity, InterfaceMethodExport, InterfaceNominalExport, InterfaceNominalKind,
    InterfaceNominalType, InterfaceParam, InterfaceSpaceExport, InterfaceStructExport,
    InterfaceStructField, InterfaceTensorEdgePolicyRequirement, InterfaceTypeParamConstraint,
    InterfaceTypeSnapshot, RouteExport, RouteHandlerKind,
};
use crate::types::SemanticParamMode;
use radix_syntax::{GenericParamKind, MemberVisibility};
use radix_types::Primitive;

fn plain_callable(ret: InterfaceTypeSnapshot) -> InterfaceCallable {
    InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: Vec::new(),
        ret: Box::new(ret),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        eligibility: None,
        device: None,
    }
}

fn plain_field(name: &str, ty: InterfaceTypeSnapshot) -> InterfaceStructField {
    InterfaceStructField {
        name: name.to_owned(),
        ty,
        optional: false,
        required: true,
        default: None,
        modifier: None,
        visibility: MemberVisibility::Public,
    }
}

fn nominal_snapshot(
    kind: InterfaceNominalKind,
    name: &str,
    identity: Option<InterfaceLibraryIdentity>,
) -> InterfaceTypeSnapshot {
    InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
        kind,
        kind_guessed: false,
        name: name.to_owned(),
        identity,
    })
}

fn module_identity(module: &str) -> InterfaceLibraryIdentity {
    InterfaceLibraryIdentity {
        provider: "test".to_owned(),
        package: Some("pkg".to_owned()),
        module_path: vec![module.to_owned()],
    }
}

#[test]
fn phase1_global_shells_allow_forward_cross_namespace_struct_and_function_references() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let zeta_id = module_identity("zeta");
    let mut alpha = FileInterface::new();
    alpha.identity = Some(module_identity("alpha"));
    alpha.insert(FileExport {
        name: "Scene".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Scene".to_owned(),
            params: Vec::new(),
            fields: vec![plain_field(
                "target",
                nominal_snapshot(InterfaceNominalKind::Struct, "Vec3", Some(zeta_id.clone())),
            )],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    alpha.insert(FileExport {
        name: "make_vec".to_owned(),
        kind: FileExportKind::Function(plain_callable(nominal_snapshot(
            InterfaceNominalKind::Struct,
            "Vec3",
            Some(zeta_id.clone()),
        ))),
    });

    let mut zeta = FileInterface::new();
    zeta.identity = Some(zeta_id.clone());
    zeta.insert(FileExport {
        name: "Vec3".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Vec3".to_owned(),
            params: Vec::new(),
            fields: vec![plain_field(
                "x",
                InterfaceTypeSnapshot::Primitive(Primitive::Int),
            )],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });

    // `alpha` sorts before `zeta` in the BTreeMap, so phase 1 must install `zeta.Vec3` before
    // phase 2/3 remaps `alpha.Scene.target` and `alpha.make_vec`.
    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("alpha".to_owned(), alpha), ("zeta".to_owned(), zeta)]),
            &mut interner,
            &mut types,
        )
        .expect("interfaces install cleanly");
    assert!(
        skipped.is_empty(),
        "expected no skipped exports: {skipped:?}"
    );

    let alpha_ns = interner.intern("alpha");
    let vec3_ty = resolver
        .imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&zeta_id),
            interner.intern("Vec3"),
        )
        .expect("Vec3 nominal installed");
    let fn_sig = resolver
        .namespace_file_function(alpha_ns, interner.intern("make_vec"))
        .expect("make_vec installed");
    assert_eq!(fn_sig.ret, vec3_ty);

    let alpha_structs = resolver.imported_file_structs_for_namespace(alpha_ns);
    assert_eq!(alpha_structs.len(), 1);
    assert_eq!(alpha_structs[0].1.len(), 1);
    assert_eq!(alpha_structs[0].1[0].ty, vec3_ty);
}

#[test]
fn partial_import_skips_poison_members_without_blocking_valid_siblings() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let missing_ty = nominal_snapshot(
        InterfaceNominalKind::Struct,
        "Missing",
        Some(module_identity("absent")),
    );

    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "BadAlias".to_owned(),
        kind: FileExportKind::TypeAlias(InterfaceAliasExport {
            name: "BadAlias".to_owned(),
            params: Vec::new(),
            body: missing_ty.clone(),
        }),
    });
    iface.insert(FileExport {
        name: "GoodConst".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Primitive(Primitive::Int),
            Some(InterfaceConstValue::Int(42)),
        ),
    });
    iface.insert(FileExport {
        name: "Boxed".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Boxed".to_owned(),
            params: Vec::new(),
            fields: vec![
                plain_field("broken", missing_ty.clone()),
                plain_field("ok", InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            ],
            methods: vec![
                InterfaceMethodExport {
                    name: "bad_method".to_owned(),
                    callable: plain_callable(missing_ty.clone()),
                    visibility: MemberVisibility::Public,
                    unavailable: Vec::new(),
                },
                InterfaceMethodExport {
                    name: "good_method".to_owned(),
                    callable: plain_callable(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                    visibility: MemberVisibility::Public,
                    unavailable: Vec::new(),
                },
            ],
            annotation_contract: None,
        }),
    });
    iface.insert(FileExport {
        name: "bad_fn".to_owned(),
        kind: FileExportKind::Function(plain_callable(missing_ty)),
    });
    iface.insert(FileExport {
        name: "good_fn".to_owned(),
        kind: FileExportKind::Function(plain_callable(InterfaceTypeSnapshot::Primitive(
            Primitive::Bool,
        ))),
    });

    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("lib".to_owned(), iface)]),
            &mut interner,
            &mut types,
        )
        .expect("partial install succeeds");

    let skipped_names: Vec<&str> = skipped.iter().map(|s| s.canonical_name.as_str()).collect();
    assert!(
        skipped_names.contains(&"BadAlias"),
        "skipped: {skipped_names:?}"
    );
    assert!(
        skipped_names.contains(&"broken"),
        "skipped: {skipped_names:?}"
    );
    assert!(
        skipped_names.contains(&"bad_method"),
        "skipped: {skipped_names:?}"
    );
    assert!(
        skipped_names.contains(&"bad_fn"),
        "skipped: {skipped_names:?}"
    );
    assert_eq!(skipped.len(), 4);

    let ns = interner.intern("lib");
    assert!(
        resolver
            .namespace_file_const(ns, interner.intern("GoodConst"))
            .is_some()
    );
    assert_eq!(
        resolver.namespace_file_const_value_canonical(ns, interner.intern("GoodConst")),
        Some(&InterfaceConstValue::Int(42))
    );
    assert!(
        resolver
            .namespace_file_function(ns, interner.intern("good_fn"))
            .is_some()
    );
    assert!(
        resolver
            .namespace_file_function(ns, interner.intern("bad_fn"))
            .is_none()
    );

    let structs = resolver.imported_file_structs_for_namespace(ns);
    assert_eq!(structs.len(), 1);
    assert_eq!(structs[0].1.len(), 1);
    assert_eq!(interner.resolve(structs[0].1[0].name), "ok");
    assert_eq!(structs[0].2.len(), 1);
    assert_eq!(interner.resolve(structs[0].2[0].name), "good_method");
}

#[test]
fn identity_bearing_alias_unifies_while_distinct_identities_mark_legacy_short_name_ambiguous() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let make_struct_iface = |identity: InterfaceLibraryIdentity| {
        let mut iface = FileInterface::new();
        iface.identity = Some(identity);
        iface.insert(FileExport {
            name: "Item".to_owned(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                is_json: false,
                implements: Vec::new(),
                name: "Item".to_owned(),
                params: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                annotation_contract: None,
            }),
        });
        iface
    };

    let id_a = module_identity("a");
    let id_b = module_identity("b");
    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([
                ("a1".to_owned(), make_struct_iface(id_a.clone())),
                ("a2".to_owned(), make_struct_iface(id_a.clone())),
                ("b1".to_owned(), make_struct_iface(id_b.clone())),
            ]),
            &mut interner,
            &mut types,
        )
        .expect("interfaces install");
    assert!(skipped.is_empty());

    let item_sym = interner.intern("Item");
    let a1_def = resolver
        .namespace_file_struct_def(interner.intern("a1"), item_sym)
        .expect("a1.Item installed");
    let a2_def = resolver
        .namespace_file_struct_def(interner.intern("a2"), item_sym)
        .expect("a2.Item installed");
    let b1_def = resolver
        .namespace_file_struct_def(interner.intern("b1"), item_sym)
        .expect("b1.Item installed");

    assert_eq!(a1_def, a2_def, "aliases of the same identity must unify");
    assert_ne!(
        a1_def, b1_def,
        "distinct module identities must stay separate"
    );
    assert!(resolver.imported_nominal_type_is_ambiguous(InterfaceNominalKind::Struct, item_sym));
    assert_eq!(
        resolver.imported_nominal_type(InterfaceNominalKind::Struct, item_sym),
        None
    );
    assert_eq!(
        resolver.imported_nominal_def_id(InterfaceNominalKind::Struct, Some(&id_a), item_sym),
        Some(a1_def)
    );
    assert_eq!(
        resolver.imported_nominal_def_id(InterfaceNominalKind::Struct, Some(&id_b), item_sym),
        Some(b1_def)
    );
}

#[test]
fn local_source_alias_key_unifies_while_distinct_paths_remain_ambiguous() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let make_local_iface = |path: &str| {
        let mut iface = FileInterface::new();
        iface.source_alias_key = Some(std::path::PathBuf::from(path));
        iface.insert(FileExport {
            name: "Item".to_owned(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                is_json: false,
                implements: Vec::new(),
                name: "Item".to_owned(),
                params: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                annotation_contract: None,
            }),
        });
        iface.insert(FileExport {
            name: "make_item".to_owned(),
            kind: FileExportKind::Function(plain_callable(nominal_snapshot(
                InterfaceNominalKind::Struct,
                "Item",
                None,
            ))),
        });
        iface
    };

    // Same local sibling imported under both namespace ("schema") and path ("./schema")
    // must unify to one DefId and not skip make_item with W0027.
    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([
                (
                    "schema".to_owned(),
                    make_local_iface("/tmp/proj/schema.fab"),
                ),
                (
                    "./schema".to_owned(),
                    make_local_iface("/tmp/proj/schema.fab"),
                ),
            ]),
            &mut interner,
            &mut types,
        )
        .expect("interfaces install");
    assert!(
        skipped.is_empty(),
        "local aliases of one sibling file must not trigger W0027: {skipped:?}"
    );

    let item_sym = interner.intern("Item");
    let ns_def = resolver
        .namespace_file_struct_def(interner.intern("schema"), item_sym)
        .expect("schema.Item installed");
    let path_def = resolver
        .namespace_file_struct_def(interner.intern("./schema"), item_sym)
        .expect("./schema.Item installed");
    assert_eq!(ns_def, path_def);
    assert!(!resolver.imported_nominal_type_is_ambiguous(InterfaceNominalKind::Struct, item_sym));

    // Distinct local files exporting the same short name must stay ambiguous.
    let mut resolver2 = Resolver::new();
    let mut interner2 = Interner::new();
    let mut types2 = TypeTable::new();
    let skipped2 = resolver2
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([
                ("a".to_owned(), make_local_iface("/tmp/proj/a.fab")),
                ("b".to_owned(), make_local_iface("/tmp/proj/b.fab")),
            ]),
            &mut interner2,
            &mut types2,
        )
        .expect("interfaces install");
    let item_sym2 = interner2.intern("Item");
    assert!(resolver2.imported_nominal_type_is_ambiguous(InterfaceNominalKind::Struct, item_sym2));
    assert!(!skipped2.is_empty());
}

#[test]
fn interface_contract_metadata_function_metadata_and_ad_routes_install() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "Ring".to_owned(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Ring".to_owned(),
            params: vec![InterfaceGenericParam::new("T", GenericParamKind::Type)],
            variants: Vec::new(),
            shared_fields: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "zero".to_owned(),
                callable: plain_callable(InterfaceTypeSnapshot::Param("T".to_owned())),
                visibility: MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            radix_contract: Some("ring".to_owned()),
        }),
    });
    iface
        .comparable_type_params
        .insert("Ring".to_owned(), vec![true]);

    let mut policy_callable = plain_callable(InterfaceTypeSnapshot::Primitive(Primitive::Int));
    policy_callable.type_params.push(InterfaceCallableParam {
        domain: None,
        domain_named: false,
        name: "V".to_owned(),
        kind: GenericParamKind::Policy,
        constraint: InterfaceTypeParamConstraint::Any,
        default: None,
    });
    policy_callable
        .tensor_edge_policy_requirements
        .push(InterfaceTensorEdgePolicyRequirement {
            policy_param: "V".to_owned(),
            element_type: InterfaceTypeSnapshot::Primitive(Primitive::Float),
            rank: 2,
        });
    policy_callable.params.push(InterfaceParam {
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        mode: SemanticParamMode::Owned,
        optional: false,
        sponte: false,
        axis: true,
        has_default: false,
    });
    iface.insert(FileExport {
        name: "convolve".to_owned(),
        kind: FileExportKind::Function(policy_callable),
    });
    iface.air_callables.insert("convolve".to_owned());
    iface
        .comparable_type_params
        .insert("convolve".to_owned(), vec![false]);
    iface
        .function_param_names
        .insert("convolve".to_owned(), vec!["axis_idx".to_owned()]);
    iface
        .unbound_size_params
        .insert("convolve".to_owned(), vec![(0, "N".to_owned(), false)]);
    iface.word_policy_params.insert(
        "convolve".to_owned(),
        vec![
            (
                1,
                "Layout".to_owned(),
                radix_hir::WordPolicySlot::RopeLayout,
            ),
            (2, "Mask".to_owned(), radix_hir::WordPolicySlot::SoftmaxMask),
        ],
    );
    iface.routes.insert(
        "/ping".to_owned(),
        RouteExport {
            route: "/ping".to_owned(),
            handler: "on_ping".to_owned(),
            opener: None,
            reply: None,
            error: None,
            kind: RouteHandlerKind::Sync,
            failable: false,
            external: false,
            span: Span::default(),
        },
    );

    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("ops".to_owned(), iface)]),
            &mut interner,
            &mut types,
        )
        .expect("install succeeds");
    assert!(
        skipped.is_empty(),
        "unexpected skipped exports: {skipped:?}"
    );

    let ns = interner.intern("ops");
    let ring_def = resolver
        .namespace_file_type_def(ns, interner.intern("Ring"))
        .expect("Ring installed");
    assert_eq!(resolver.imported_contract_role(ring_def), Some("ring"));
    assert_eq!(
        resolver.imported_contract_type_params(ring_def),
        Some(&[interner.intern("T")][..])
    );
    assert_eq!(
        resolver.imported_comparable_nominals().get(&ring_def),
        Some(&vec![true])
    );

    let conv = interner.intern("convolve");
    assert!(resolver.namespace_file_is_air(ns, conv));
    assert_eq!(
        resolver.namespace_file_axis_params_canonical(ns, conv),
        Some(&[true][..])
    );
    assert_eq!(
        resolver.namespace_file_function_comparable_canonical(ns, conv),
        Some(&[false][..])
    );
    assert_eq!(
        resolver.namespace_file_function_param_names_canonical(ns, conv),
        Some(&[interner.intern("axis_idx")][..])
    );
    assert_eq!(
        resolver.namespace_file_function_unbound_size_params(ns, conv),
        Some(&[(0, interner.intern("N"), false)][..])
    );
    assert_eq!(
        resolver.namespace_file_function_word_policy_params(ns, conv),
        Some(
            &[
                (
                    1,
                    interner.intern("Layout"),
                    radix_hir::WordPolicySlot::RopeLayout
                ),
                (
                    2,
                    interner.intern("Mask"),
                    radix_hir::WordPolicySlot::SoftmaxMask
                )
            ][..]
        )
    );
    assert_eq!(
        resolver.namespace_file_function_word_policy_params(ns, interner.intern("missing")),
        None
    );
    let (_policy_def, reqs) = resolver
        .namespace_file_tensor_edge_policy_requirements_canonical(ns, conv)
        .expect("policy requirements recorded");
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].rank, 2);

    assert_eq!(resolver.imported_ad_routes().len(), 1);
    let route = &resolver.imported_ad_routes()[0];
    assert_eq!(interner.resolve(route.route), "/ping");
    assert_eq!(route.opener, types.primitive(Primitive::None));
    assert_eq!(route.reply, types.primitive(Primitive::Void));
}

#[test]
fn imported_spellings_records_structs_enums_and_two_and_three_part_variants() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "Point".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Point".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    iface.insert(FileExport {
        name: "Color".to_owned(),
        kind: FileExportKind::Enum(InterfaceNominalExport {
            name: "Color".to_owned(),
            params: Vec::new(),
            methods: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
            variants: vec![InterfaceEnumVariant {
                name: "Red".to_owned(),
                fields: Vec::new(),
            }],
        }),
    });

    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("geo".to_owned(), iface)]),
            &mut interner,
            &mut types,
        )
        .expect("install succeeds");

    let ns = interner.intern("geo");
    let point_def = resolver
        .namespace_file_struct_def(ns, interner.intern("Point"))
        .expect("Point installed");
    let color_def = resolver
        .namespace_file_type_def(ns, interner.intern("Color"))
        .expect("Color installed");
    let red_def = resolver
        .variant_child(color_def, interner.intern("Red"))
        .expect("Red variant installed");

    let spellings = resolver.imported_spellings(&interner);
    assert_eq!(
        spellings.by_def.get(&point_def).map(String::as_str),
        Some("geo.Point")
    );
    assert_eq!(
        spellings.by_def.get(&color_def).map(String::as_str),
        Some("geo.Color")
    );
    assert_eq!(
        spellings.by_def.get(&red_def).map(String::as_str),
        Some("geo.Red")
    );
    assert_eq!(
        spellings.by_def_pattern.get(&red_def).map(String::as_str),
        Some("geo.Color.Red")
    );
}

#[test]
fn imported_spellings_record_bare_name_for_selective_space_import() {
    // A selective import of a sibling space (`import from "./space" let { Grid }`)
    // is keyed by its import path, which the target-pack spelling loop skips as an
    // unparseable qualified prefix. The nominal identity must still carry the bare
    // binding spelling, or canonical type rendering falls back to `def_N`.
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "Grid".to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Grid".to_owned(),
            params: Vec::new(),
            witness_kinds: Vec::new(),
            value_params: Vec::new(),
            axes: Vec::new(),
            methods: Vec::new(),
            is_derived: false,
            relation: None,
            mapping: None,
            domain: None,
            family: None,
            binder: None,
        }),
    });
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("./space".to_owned(), iface)]),
            &mut interner,
            &mut types,
        )
        .expect("install succeeds");

    let ns = interner.intern("./space");
    let grid_def = resolver
        .namespace_file_type_def(ns, interner.intern("Grid"))
        .expect("Grid installed");
    let binding = resolver.fresh_def_id();
    resolver.register_unbound_symbol(Symbol {
        def_id: binding,
        name: interner.intern("Grid"),
        kind: SymbolKind::Local,
        ty: None,
        mutable: false,
        span: Span::default(),
    });
    resolver.bind_selective_type_import(binding, ns, interner.intern("Grid"));

    let spellings = resolver.imported_spellings(&interner);
    assert_eq!(
        spellings.by_def.get(&grid_def).map(String::as_str),
        Some("Grid")
    );
    let space_ty = types.intern(Type::Space(grid_def));
    assert_eq!(
        spellings.by_type.get(&space_ty).map(String::as_str),
        Some("Grid")
    );
}

#[test]
fn receiver_write_summary_preserves_unknown_and_proven_states() {
    let mut interface = FileInterface::new();
    let methods = [
        ("write", Some(true)),
        ("read", Some(false)),
        ("unknown", None),
    ]
    .into_iter()
    .map(|(name, effect)| {
        let mut callable = plain_callable(InterfaceTypeSnapshot::Primitive(Primitive::Void));
        callable.mutates_receiver = effect;
        InterfaceMethodExport {
            name: name.to_owned(),
            callable,
            visibility: MemberVisibility::Public,
            unavailable: Vec::new(),
        }
    })
    .collect();
    interface.insert(FileExport {
        name: "Box".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Box".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods,
            annotation_contract: None,
        }),
    });
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("model".to_owned(), interface)]),
            &mut interner,
            &mut types,
        )
        .expect("install interface");
    let structs = resolver.imported_file_structs();
    let methods = &structs[0].2;
    for (name, expected) in [
        ("write", Some(true)),
        ("read", Some(false)),
        ("unknown", None),
    ] {
        let symbol = interner.intern(name);
        assert_eq!(
            methods
                .iter()
                .find(|method| method.name == symbol)
                .unwrap()
                .mutates_receiver,
            expected
        );
    }
}

#[test]
fn imported_file_interfaces_preserve_empty_surfaces_and_exclude_other_exports() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut iface = FileInterface::new();
    for (name, methods) in [
        ("Empty", Vec::new()),
        (
            "Named",
            vec![InterfaceMethodExport {
                name: "name".to_owned(),
                callable: plain_callable(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                visibility: MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
        ),
    ] {
        iface.insert(FileExport {
            name: name.to_owned(),
            kind: FileExportKind::Interface(InterfaceNominalExport {
                name: name.to_owned(),
                params: Vec::new(),
                variants: Vec::new(),
                shared_fields: Vec::new(),
                methods,
                radix_contract: None,
            }),
        });
    }
    iface.insert(FileExport {
        name: "Item".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Item".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "other".to_owned(),
                callable: plain_callable(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                visibility: MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });
    iface.insert(FileExport {
        name: "func".to_owned(),
        kind: FileExportKind::Function(plain_callable(InterfaceTypeSnapshot::Primitive(
            Primitive::Int,
        ))),
    });
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("api".to_owned(), iface)]),
            &mut interner,
            &mut types,
        )
        .unwrap();
    let ns = interner.intern("api");
    let empty_name = interner.intern("Empty");
    let named_name = interner.intern("Named");
    let empty = resolver.namespace_file_type_def(ns, empty_name).unwrap();
    let named = resolver.namespace_file_type_def(ns, named_name).unwrap();
    let surfaces = resolver.imported_file_interface_surfaces();
    let nonempty = resolver.imported_file_interfaces();
    assert_eq!(nonempty.len(), 1);
    assert_eq!(nonempty[0].0, named);
    assert_eq!(surfaces.len(), 2);
    assert!(
        surfaces
            .iter()
            .any(|(id, methods)| *id == empty && methods.is_empty())
    );
    assert!(surfaces.iter().any(|(id, methods)| *id == named
        && methods.len() == 1
        && interner.resolve(methods[0].surface_name) == "name"));
}

#[test]
fn imported_callable_discipline_uses_signature_flags() {
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut iface = FileInterface::new();
    for (name, capturing, pure, static_) in [
        ("plain", false, false, false),
        ("pure_only", false, true, false),
        ("static_only", false, false, true),
        ("capturing", true, false, false),
    ] {
        let mut callable = plain_callable(InterfaceTypeSnapshot::Primitive(Primitive::Int));
        callable.is_capturing = capturing;
        callable.is_pure = pure;
        callable.is_static = static_;
        iface.insert(FileExport {
            name: name.to_owned(),
            kind: FileExportKind::Function(callable),
        });
    }
    iface.insert(FileExport {
        name: "Value".to_owned(),
        kind: FileExportKind::TypeAlias(InterfaceAliasExport {
            name: "Value".to_owned(),
            params: Vec::new(),
            body: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        }),
    });
    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("lib".to_owned(), iface)]),
            &mut interner,
            &mut types,
        )
        .expect("install succeeds");
    assert!(skipped.is_empty());
    let ns = interner.intern("lib");
    for (name, expected) in [
        ("plain", (false, false, false)),
        ("pure_only", (false, true, false)),
        ("static_only", (false, false, true)),
        ("capturing", (true, false, false)),
    ] {
        let member = interner.intern(name);
        assert_eq!(
            resolver.namespace_export_callable_discipline(ns, member),
            Some(expected)
        );
        assert_eq!(
            resolver.namespace_export_is_pure(ns, member),
            Some(expected.1)
        );
    }
    let value = interner.intern("Value");
    let missing = interner.intern("missing");
    assert_eq!(
        resolver.namespace_export_callable_discipline(ns, value),
        None
    );
    assert_eq!(
        resolver.namespace_export_callable_discipline(ns, missing),
        None
    );
    assert_eq!(
        resolver.namespace_export_callable_discipline(missing, value),
        None
    );
}

#[test]
fn assoc_size_import_availability_and_conflicts() {
    use crate::file_interface::{
        InterfaceAssocSizeSupply as Supply, InterfaceAssocSizeSupplyRow as Row,
    };
    let make = |rows: Option<Vec<Row>>| {
        let mut iface = FileInterface::new();
        iface.identity = Some(module_identity("same"));
        iface.insert(FileExport {
            name: "Item".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                is_json: false,
                implements: vec![],
                name: "Item".into(),
                params: vec![],
                fields: vec![],
                methods: vec![],
                annotation_contract: None,
            }),
        });
        if let Some(rows) = rows {
            iface.assoc_size_supplies.insert("Item".into(), rows);
        }
        iface
    };
    let literal = vec![Row {
        name: "N".into(),
        supply: Supply::Literal(4),
    }];
    for (a, b, expected) in [
        (Some(vec![]), Some(vec![]), Some(vec![])),
        (None, None, None),
        (Some(literal.clone()), None, None),
        (Some(literal.clone()), Some(vec![]), None),
        (
            Some(literal.clone()),
            Some(literal.clone()),
            Some(literal.clone()),
        ),
    ] {
        let mut resolver = Resolver::new();
        let mut interner = Interner::new();
        interner.intern("consumer-only");
        let mut types = TypeTable::new();
        resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([("a".into(), make(a)), ("b".into(), make(b))]),
                &mut interner,
                &mut types,
            )
            .unwrap();
        let a = interner.intern("a");
        let b = interner.intern("b");
        let member = interner.intern("Item");
        let id = resolver.namespace_file_struct_def(a, member).unwrap();
        assert_eq!(resolver.namespace_file_struct_def(b, member), Some(id));
        assert_eq!(
            resolver.snapshot_assoc_size_supplies(id, &interner),
            expected
        );
        {
            let restored = radix::module::hir::resolver_snapshot::resolver_from_snapshot(
                radix::module::hir::resolver_snapshot::resolver_to_snapshot(&resolver),
            );
            assert_eq!(restored.snapshot_assoc_size_supplies(id, &interner), None);
        }
    }
}

#[test]
fn library_identity_twins_resolve_signatures_without_cross_module_binding() {
    for reverse in [false, true] {
        let mut resolver = Resolver::new();
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let provider = InterfaceLibraryIdentity {
            provider: "norma".into(),
            package: None,
            module_path: vec!["lir".into(), "ir".into()],
        };
        let package = InterfaceLibraryIdentity {
            provider: "package".into(),
            package: Some("norma".into()),
            module_path: provider.module_path.clone(),
        };
        let (installed, referenced) = if reverse {
            (&provider, &package)
        } else {
            (&package, &provider)
        };
        let mut lir = FileInterface::new();
        lir.identity = Some(installed.clone());
        let struct_export = || FileExport {
            name: "Inst".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                is_json: false,
                implements: Vec::new(),
                name: "Inst".into(),
                params: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                annotation_contract: None,
            }),
        };
        lir.insert(struct_export());
        let mut isa = FileInterface::new();
        let mut isa_id = package.clone();
        isa_id.module_path[0] = "isa".into();
        isa.identity = Some(isa_id.clone());
        isa.insert(struct_export());
        let mut helpers = FileInterface::new();
        helpers.identity = Some(module_identity("helpers"));
        helpers.insert(FileExport {
            name: "validate".into(),
            kind: FileExportKind::Function(plain_callable(nominal_snapshot(
                InterfaceNominalKind::Struct,
                "Inst",
                Some(referenced.clone()),
            ))),
        });
        let mut missing = referenced.clone();
        missing.module_path[0] = "other".into();
        helpers.insert(FileExport {
            name: "missing".into(),
            kind: FileExportKind::Function(plain_callable(nominal_snapshot(
                InterfaceNominalKind::Struct,
                "Inst",
                Some(missing),
            ))),
        });
        let skipped = resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([
                    ("lir".into(), lir),
                    ("isa".into(), isa),
                    ("helpers".into(), helpers),
                ]),
                &mut interner,
                &mut types,
            )
            .unwrap();
        assert_eq!(skipped.len(), 1, "{skipped:?}");
        let name = interner.intern("Inst");
        let lir_ty = resolver
            .imported_nominal_type_by_identity(InterfaceNominalKind::Struct, Some(installed), name)
            .unwrap();
        let isa_ty = resolver
            .imported_nominal_type_by_identity(InterfaceNominalKind::Struct, Some(&isa_id), name)
            .unwrap();
        assert_ne!(lir_ty, isa_ty);
        let ns = interner.intern("helpers");
        let validate = interner.intern("validate");
        assert_eq!(
            resolver.namespace_file_function(ns, validate).unwrap().ret,
            lir_ty
        );
        assert!(resolver.canonical_identity_known(referenced));
    }
}

#[test]
fn restore_artifact_nominals_unwraps_reexported_facade_names_and_identities() {
    let empty_hir = radix_hir::HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let facade_identity = InterfaceLibraryIdentity {
        provider: "package".into(),
        package: Some("norma".into()),
        module_path: vec!["lir".into()],
    };
    let child_identity = InterfaceLibraryIdentity {
        provider: "package".into(),
        package: Some("norma".into()),
        module_path: vec!["lir".into(), "program".into()],
    };

    // Case 1: both facade re-export (`program.DataObject`) and direct child import
    // (`DataObject`) share one `DefId`; reload must never record the dotted name or
    // facade identity regardless of map iteration order.
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut resolver = Resolver::new();
    let def_id = DefId(42);
    let ty = types.intern(Type::Struct(def_id));
    let struct_export = ImportedFileExport::Struct(ImportedFileStruct {
        is_json: false,
        implements: Vec::new(),
        def_id,
        ty,
        fields: Vec::new(),
        methods: Vec::new(),
        type_params: Vec::new(),
    });
    let dotted = interner.intern("program.DataObject");
    let short = interner.intern("DataObject");
    let lir_ns = interner.intern("lir");
    let program_ns = interner.intern("program");

    let mut facade_exports = FxHashMap::default();
    facade_exports.insert(dotted, struct_export.clone());
    let mut child_exports = FxHashMap::default();
    child_exports.insert(short, struct_export);

    resolver.imported_interfaces.file_interfaces.insert(
        lir_ns,
        ImportedFileInterface::new(
            facade_exports,
            FxHashMap::default(),
            false,
            Some(facade_identity.clone()),
        ),
    );
    resolver.imported_interfaces.file_interfaces.insert(
        program_ns,
        ImportedFileInterface::new(
            child_exports,
            FxHashMap::default(),
            false,
            Some(child_identity.clone()),
        ),
    );

    resolver.restore_artifact_nominals(&empty_hir, &types, &mut interner);

    let sym = resolver.get_symbol(def_id).expect("restored struct symbol");
    assert_eq!(interner.resolve(sym.name), "DataObject");
    assert_eq!(
        resolver.imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&child_identity),
            short,
        ),
        Some(ty)
    );
    assert_eq!(
        resolver.imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&facade_identity),
            dotted,
        ),
        None
    );
    let identities: Vec<_> = resolver
        .imported_nominal_identities()
        .map(|(id, kind, identity, name)| {
            (
                id,
                kind,
                identity.clone(),
                interner.resolve(name).to_owned(),
            )
        })
        .collect();
    assert_eq!(
        identities,
        vec![(
            def_id,
            InterfaceNominalKind::Struct,
            child_identity.clone(),
            "DataObject".to_owned(),
        )]
    );

    // Case 2: facade-only localized re-export where the unqualified name was never
    // interned before reload.
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut resolver = Resolver::new();
    let def_id = DefId(77);
    let ty = types.intern(Type::Struct(def_id));
    let canonical_dotted = interner.intern("program.DataObject");
    let localized_dotted = interner.intern("programma.DataObject");
    let lir_ns = interner.intern("lir");
    let mut exports = FxHashMap::default();
    exports.insert(
        localized_dotted,
        ImportedFileExport::Struct(ImportedFileStruct {
            is_json: false,
            implements: Vec::new(),
            def_id,
            ty,
            fields: Vec::new(),
            methods: Vec::new(),
            type_params: Vec::new(),
        }),
    );
    let mut canonical_exports = FxHashMap::default();
    canonical_exports.insert(canonical_dotted, localized_dotted);
    resolver.imported_interfaces.file_interfaces.insert(
        lir_ns,
        ImportedFileInterface::new(
            exports,
            canonical_exports,
            false,
            Some(facade_identity.clone()),
        ),
    );

    assert!(interner.lookup("DataObject").is_none());
    resolver.restore_artifact_nominals(&empty_hir, &types, &mut interner);

    let sym = resolver.get_symbol(def_id).expect("restored struct symbol");
    assert_eq!(interner.resolve(sym.name), "DataObject");
    let short = interner.lookup("DataObject").expect("interned short name");
    assert_eq!(
        resolver.imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&child_identity),
            short,
        ),
        Some(ty)
    );
    assert_eq!(
        resolver.imported_nominal_type_by_identity(
            InterfaceNominalKind::Struct,
            Some(&facade_identity),
            canonical_dotted,
        ),
        None
    );
}

#[test]
fn portable_mapping_cycle_is_rejected() {
    use crate::file_interface::{InterfaceSpaceMapping, InterfaceSpaceRef};
    let named = |name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            name: name.into(),
            identity: None,
            kind_guessed: false,
        })
    };
    let mut iface = FileInterface::new();
    for (name, target) in [("A", "B"), ("B", "A")] {
        iface.insert(FileExport {
            name: name.into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: name.into(),
                params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
                axes: vec![],
                methods: vec![],
                is_derived: true,
                domain: None,
                relation: None,
                mapping: Some(InterfaceSpaceMapping {
                    type_param_names: vec![],
                    domain: named(target),
                    codomain: named("Leaf"),
                    alias: None,
                }),
                family: None,
                binder: None,
            }),
        });
    }
    assert!(portable_mapping_has_cycle(&iface, "A"));
    assert!(portable_mapping_has_cycle(&iface, "B"));
    let FileExportKind::Space(space) = &mut iface.exports.get_mut("B").unwrap().kind else {
        panic!("space")
    };
    space.mapping.as_mut().unwrap().domain = named("Leaf");
    assert!(!portable_mapping_has_cycle(&iface, "A"));
}

#[test]
fn refined_point_snapshot_import_preserves_unknown_predicate_and_unique_witnesses() {
    use crate::file_interface::{
        import_interface_type_with_resolver, snapshot_interface_type_with_resolver,
    };
    use radix_types::{SpaceAxisValue, SpacePredicateExpr, SpaceRef};

    let mut producer_interner = Interner::new();
    let mut producer_types = TypeTable::new();
    let mut producer_resolver = Resolver::new();
    let name = producer_interner.intern("Grid");
    let def = producer_resolver.fresh_def_id();
    let space_ty = producer_types.intern(Type::Space(def));
    producer_resolver.register_unbound_symbol(Symbol {
        def_id: def,
        name,
        kind: SymbolKind::Space,
        ty: Some(space_ty),
        mutable: false,
        span: Span::default(),
    });
    let original_span = (12, 27);
    let point = producer_types.point(SpaceRef::Refine {
        base: Box::new(SpaceRef::Named(def)),
        span: original_span,
    });
    let unknown = snapshot_interface_type_with_resolver(
        point,
        &producer_types,
        &producer_interner,
        &producer_resolver,
    )
    .expect("snapshot unknown refined point");
    assert!(
        matches!(&unknown, InterfaceTypeSnapshot::Point(space) if matches!(space.as_ref(), crate::file_interface::InterfaceSpaceRef::Refine { predicate: None, .. }))
    );
    producer_types.register_space_refinement(
        original_span,
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(false)),
    );
    let known = snapshot_interface_type_with_resolver(
        point,
        &producer_types,
        &producer_interner,
        &producer_resolver,
    )
    .expect("snapshot known refined point");

    let mut consumer_types = TypeTable::new();
    let mut consumer_interner = Interner::new();
    let mut consumer_resolver = Resolver::new();
    let mut iface = FileInterface::new();
    iface.insert(FileExport {
        name: "Grid".into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Grid".into(),
            params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            domain: None,
            relation: None,
            mapping: None,
            family: None,
            binder: None,
        }),
    });
    assert!(
        consumer_resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([("geom".into(), iface)]),
                &mut consumer_interner,
                &mut consumer_types
            )
            .expect("install")
            .is_empty()
    );
    let imported_unknown = import_interface_type_with_resolver(
        &unknown,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
    )
    .expect("import unknown point");
    let imported_known = import_interface_type_with_resolver(
        &known,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
    )
    .expect("import known point");
    let Type::Point(SpaceRef::Refine {
        span: unknown_span,
        base,
    }) = consumer_types.get(imported_unknown)
    else {
        panic!("unknown refined point")
    };
    let unknown_span = *unknown_span;
    let SpaceRef::Named(consumer_def) = **base else {
        panic!("nominal base")
    };
    let Type::Point(SpaceRef::Refine {
        span: known_span, ..
    }) = consumer_types.get(imported_known)
    else {
        panic!("known refined point")
    };
    let known_span = *known_span;
    assert_ne!(unknown_span, known_span);
    assert!(consumer_types.space_refinement(unknown_span).is_none());
    assert_eq!(
        consumer_types.space_refinement(known_span),
        Some(&SpacePredicateExpr::Value(SpaceAxisValue::Bool(false)))
    );
    consumer_types.register_space_domain(
        consumer_def,
        radix_types::SpaceDomainSpec {
            space_def_id: consumer_def,
            type_param_names: vec![],
            axes: vec![],
            methods: vec![],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    let unknown_ref = match consumer_types.get(imported_unknown) {
        Type::Point(space) => space.clone(),
        _ => unreachable!(),
    };
    assert!(
        consumer_types
            .resolve_space_ref_domain_readonly(&unknown_ref)
            .unwrap()
            .is_none()
    );
    assert!(
        consumer_types
            .resolve_space_ref_domain(&unknown_ref)
            .unwrap()
            .is_none()
    );

    let mut restored = TypeTable::from_snapshot(consumer_types.snapshot()).expect("restore");
    let third = import_interface_type_with_resolver(
        &known,
        &mut restored,
        &mut consumer_interner,
        &consumer_resolver,
    )
    .expect("import after restore");
    let Type::Point(SpaceRef::Refine {
        span: third_span, ..
    }) = restored.get(third)
    else {
        panic!("restored refined point")
    };
    assert_ne!(*third_span, unknown_span);
    assert_ne!(*third_span, known_span);
    assert!(restored.space_refinement(unknown_span).is_none());
}

#[test]
fn refined_point_snapshot_import_reuses_witness_for_matching_known_predicate() {
    use crate::file_interface::{
        InterfaceSpaceAxisValue, InterfaceSpacePredicateExpr, InterfaceSpaceRef,
        import_interface_type_with_identity, import_interface_type_with_resolver,
    };
    use radix_types::{SpaceAxisValue, SpacePredicateExpr, SpaceRef};

    let mut consumer_types = TypeTable::new();
    let mut consumer_interner = Interner::new();
    let mut consumer_resolver = Resolver::new();
    let id_a = module_identity("geom_a");
    let id_b = module_identity("geom_b");
    let mut iface = FileInterface::new().with_identity(id_a.clone());
    iface.insert(FileExport {
        name: "Grid".into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Grid".into(),
            params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            domain: None,
            relation: None,
            mapping: None,
            family: None,
            binder: None,
        }),
    });
    assert!(
        consumer_resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([("geom".into(), iface)]),
                &mut consumer_interner,
                &mut consumer_types,
            )
            .expect("install")
            .is_empty()
    );

    let producer_span = (12, 27);
    let base = InterfaceSpaceRef::Named(InterfaceNominalType {
        kind: InterfaceNominalKind::Space,
        kind_guessed: false,
        name: "Grid".into(),
        identity: Some(id_a.clone()),
    });
    let known_snapshot = InterfaceTypeSnapshot::Point(Box::new(InterfaceSpaceRef::Refine {
        base: Box::new(base.clone()),
        span: producer_span,
        predicate: Some(Box::new(InterfaceSpacePredicateExpr::Value(
            InterfaceSpaceAxisValue::Bool(false),
        ))),
    }));
    let unknown_snapshot = InterfaceTypeSnapshot::Point(Box::new(InterfaceSpaceRef::Refine {
        base: Box::new(base),
        span: producer_span,
        predicate: None,
    }));

    let first_ty = import_interface_type_with_resolver(
        &known_snapshot,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
    )
    .expect("first known import");
    let second_ty = import_interface_type_with_resolver(
        &known_snapshot,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
    )
    .expect("second known import");
    let same_identity_ty = import_interface_type_with_identity(
        &known_snapshot,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
        Some(&id_a),
    )
    .expect("explicit matching identity import");
    let other_identity_ty = import_interface_type_with_identity(
        &known_snapshot,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
        Some(&id_b),
    )
    .expect("distinct identity import");
    let unknown_first_ty = import_interface_type_with_resolver(
        &unknown_snapshot,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
    )
    .expect("first unknown import");
    let unknown_second_ty = import_interface_type_with_resolver(
        &unknown_snapshot,
        &mut consumer_types,
        &mut consumer_interner,
        &consumer_resolver,
    )
    .expect("second unknown import");

    let point_space = |ty| match consumer_types.get(ty) {
        Type::Point(space) => space.clone(),
        other => panic!("expected point type, got {other:?}"),
    };
    let first_ref = point_space(first_ty);
    let second_ref = point_space(second_ty);
    let same_identity_ref = point_space(same_identity_ty);
    let other_identity_ref = point_space(other_identity_ty);
    let unknown_first_ref = point_space(unknown_first_ty);
    let unknown_second_ref = point_space(unknown_second_ty);

    assert_eq!(first_ty, second_ty);
    assert_eq!(first_ty, same_identity_ty);
    assert!(consumer_types.space_refs_equal(&first_ref, &second_ref));
    assert!(consumer_types.space_refs_equal(&first_ref, &same_identity_ref));
    assert!(!consumer_types.space_refs_equal(&first_ref, &other_identity_ref));
    assert!(!consumer_types.space_refs_equal(&first_ref, &unknown_first_ref));
    assert!(!consumer_types.space_refs_equal(&unknown_first_ref, &unknown_second_ref));

    let SpaceRef::Refine {
        span: known_span, ..
    } = first_ref
    else {
        panic!("expected refined space")
    };
    let SpaceRef::Refine {
        span: unknown_span, ..
    } = unknown_first_ref
    else {
        panic!("expected refined space")
    };
    assert_ne!(known_span, producer_span);
    assert_ne!(unknown_span, producer_span);
    assert_eq!(
        consumer_types.space_refinement(known_span),
        Some(&SpacePredicateExpr::Value(SpaceAxisValue::Bool(false)))
    );
    assert!(consumer_types.space_refinement(unknown_span).is_none());
}

#[test]
fn nested_domain_witnesses_deduplicate_and_dangling_projections_fail() {
    use crate::file_interface::{
        InterfaceIndexSnapshot, InterfaceSpaceAxisDomain, InterfaceSpaceAxisValue,
        InterfaceSpaceDomain, InterfaceSpaceDomainAxis, InterfaceSpaceDomainMethod,
        InterfaceSpacePredicateExpr, InterfaceSpacePredicateProjectionStep, InterfaceSpaceRef,
        import_space_domain_parts_with_identity, import_space_ref_with_identity,
    };
    use radix_types::{SpaceAxisDomain, SpacePredicateExpr};

    let worker_id = module_identity("worker");
    let link_id = module_identity("link");
    let other_id = module_identity("other");

    let worker_nominal = InterfaceSpaceRef::Named(InterfaceNominalType {
        kind: InterfaceNominalKind::Space,
        kind_guessed: false,
        name: "Worker".into(),
        identity: Some(worker_id.clone()),
    });
    let worker_domain = InterfaceSpaceDomain {
        type_param_names: vec![],
        axes: vec![InterfaceSpaceDomainAxis {
            name: "team".into(),
            origin: None,
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
            domain: InterfaceSpaceAxisDomain::IntRange {
                start: InterfaceSpaceAxisValue::Int(0),
                end: InterfaceSpaceAxisValue::Int(4),
                inclusive: false,
                step: 1,
            },
            extent: InterfaceIndexSnapshot::Literal(4),
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![InterfaceSpaceDomainMethod {
            name: "key".into(),
            origin: None,
            return_ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
            axis_deps: vec![0],
            size_bindings: vec![],
        }],
        predicate: InterfaceSpacePredicateExpr::Value(InterfaceSpaceAxisValue::Bool(true)),
    };

    let filtered_worker_ref = InterfaceSpaceRef::Refine {
        base: Box::new(worker_nominal.clone()),
        span: (5, 19),
        predicate: Some(Box::new(InterfaceSpacePredicateExpr::Value(
            InterfaceSpaceAxisValue::Bool(true),
        ))),
    };
    let link_domain = InterfaceSpaceDomain {
        type_param_names: vec![],
        axes: vec![InterfaceSpaceDomainAxis {
            name: "sender".into(),
            origin: None,
            ty: InterfaceTypeSnapshot::Point(Box::new(filtered_worker_ref.clone())),
            domain: InterfaceSpaceAxisDomain::Space(filtered_worker_ref.clone()),
            extent: InterfaceIndexSnapshot::Literal(4),
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: InterfaceSpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![InterfaceSpacePredicateProjectionStep::Axis {
                order: 0,
                name: "team".into(),
            }],
            ty: InterfaceTypeSnapshot::Point(Box::new(filtered_worker_ref.clone())),
        },
    };

    let mut worker_iface = FileInterface::new().with_identity(worker_id.clone());
    worker_iface.insert(FileExport {
        name: "Worker".into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Worker".into(),
            params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            domain: Some(worker_domain.clone()),
            relation: None,
            mapping: None,
            family: None,
            binder: None,
        }),
    });

    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    assert!(
        resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([("worker".into(), worker_iface)]),
                &mut interner,
                &mut types,
            )
            .expect("install worker")
            .is_empty()
    );

    // 1. Nested SpaceAxisDomain::Space(Refine) and Projection { ty: Point(Refine) } propagate
    //    interface_identity so repeated imports share one witness while distinct identities diverge.
    let first = import_space_domain_parts_with_identity(
        &link_domain,
        &mut types,
        &mut interner,
        &resolver,
        Some(&link_id),
    )
    .expect("first nested domain import");
    let second = import_space_domain_parts_with_identity(
        &link_domain,
        &mut types,
        &mut interner,
        &resolver,
        Some(&link_id),
    )
    .expect("second nested domain import");
    let distinct = import_space_domain_parts_with_identity(
        &link_domain,
        &mut types,
        &mut interner,
        &resolver,
        Some(&other_id),
    )
    .expect("distinct identity nested domain import");

    let SpaceAxisDomain::Space(ref first_axis_ref) = first.axes[0].domain else {
        panic!("expected nested Space axis domain");
    };
    let SpaceAxisDomain::Space(ref second_axis_ref) = second.axes[0].domain else {
        panic!("expected nested Space axis domain");
    };
    let SpaceAxisDomain::Space(ref distinct_axis_ref) = distinct.axes[0].domain else {
        panic!("expected nested Space axis domain");
    };
    assert!(types.space_refs_equal(first_axis_ref, second_axis_ref));
    assert!(!types.space_refs_equal(first_axis_ref, distinct_axis_ref));

    let SpacePredicateExpr::Projection { ty: first_ty, .. } = first.predicate else {
        panic!("expected projection predicate");
    };
    let SpacePredicateExpr::Projection { ty: second_ty, .. } = second.predicate else {
        panic!("expected projection predicate");
    };
    let SpacePredicateExpr::Projection {
        ty: distinct_ty, ..
    } = distinct.predicate
    else {
        panic!("expected projection predicate");
    };
    assert_eq!(first_ty, second_ty);
    assert_ne!(first_ty, distinct_ty);

    // 2. Reject dangling/invalid projections on both domain import and SpaceRef::Refine import.
    let bad_cases = [
        // Empty steps
        InterfaceSpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![],
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
        },
        // Out-of-range outer axis
        InterfaceSpacePredicateExpr::Projection {
            axis: 2,
            steps: vec![InterfaceSpacePredicateProjectionStep::Axis {
                order: 0,
                name: "team".into(),
            }],
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
        },
        // Wrong inner axis name
        InterfaceSpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![InterfaceSpacePredicateProjectionStep::Axis {
                order: 0,
                name: "missing".into(),
            }],
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
        },
        // Out-of-range inner method order
        InterfaceSpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![InterfaceSpacePredicateProjectionStep::Method {
                order: 4,
                name: "key".into(),
            }],
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
        },
        // Multi-step projection through non-point scalar axis
        InterfaceSpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![
                InterfaceSpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: "team".into(),
                },
                InterfaceSpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: "sub".into(),
                },
            ],
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
        },
    ];
    for bad_pred in bad_cases {
        let mut bad_domain = link_domain.clone();
        bad_domain.predicate = bad_pred.clone();
        assert!(
            import_space_domain_parts_with_identity(
                &bad_domain,
                &mut types,
                &mut interner,
                &resolver,
                Some(&link_id),
            )
            .is_err(),
            "expected dangling projection domain to be rejected: {bad_pred:?}"
        );
    }

    // Projection on a scalar axis (Worker.team is IntRange) must fail on Refine import.
    let bad_scalar_refine = InterfaceSpaceRef::Refine {
        base: Box::new(worker_nominal.clone()),
        span: (1, 2),
        predicate: Some(Box::new(InterfaceSpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![InterfaceSpacePredicateProjectionStep::Axis {
                order: 0,
                name: "team".into(),
            }],
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
        })),
    };
    assert!(
        import_space_ref_with_identity(
            &bad_scalar_refine,
            &mut types,
            &mut interner,
            Some(&resolver),
            Some(&worker_id),
        )
        .is_err()
    );

    // Dangling nested SpaceAxisDomain::Space nominal reference fails cleanly.
    let mut dangling_domain = link_domain.clone();
    dangling_domain.axes[0].domain =
        InterfaceSpaceAxisDomain::Space(InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            kind_guessed: false,
            name: "NoSuchSpace".into(),
            identity: Some(worker_id.clone()),
        }));
    assert!(
        import_space_domain_parts_with_identity(
            &dangling_domain,
            &mut types,
            &mut interner,
            &resolver,
            Some(&link_id),
        )
        .is_err()
    );

    // 3. Forward cross-namespace order (`alpha` < `zeta`): Phase 2c catches dangling projection
    //    into `zeta.Worker` after `zeta` installs, removes `alpha.BadLink` domain, and records skip.
    let alpha_id = module_identity("alpha");
    let zeta_id = module_identity("zeta");
    let zeta_worker_ref = InterfaceSpaceRef::Named(InterfaceNominalType {
        kind: InterfaceNominalKind::Space,
        kind_guessed: false,
        name: "Worker".into(),
        identity: Some(zeta_id.clone()),
    });
    let mut alpha_iface = FileInterface::new().with_identity(alpha_id);
    alpha_iface.insert(FileExport {
        name: "BadLink".into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "BadLink".into(),
            params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            domain: Some(InterfaceSpaceDomain {
                type_param_names: vec![],
                axes: vec![InterfaceSpaceDomainAxis {
                    name: "sender".into(),
                    origin: None,
                    ty: InterfaceTypeSnapshot::Point(Box::new(zeta_worker_ref.clone())),
                    domain: InterfaceSpaceAxisDomain::Space(zeta_worker_ref),
                    extent: InterfaceIndexSnapshot::Literal(4),
                    requires_runtime_uniqueness_check: false,
                }],
                methods: vec![],
                predicate: InterfaceSpacePredicateExpr::Projection {
                    axis: 0,
                    steps: vec![InterfaceSpacePredicateProjectionStep::Axis {
                        order: 0,
                        name: "bogus".into(),
                    }],
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
                },
            }),
            relation: None,
            mapping: None,
            family: None,
            binder: None,
        }),
    });
    let mut zeta_iface = FileInterface::new().with_identity(zeta_id);
    zeta_iface.insert(FileExport {
        name: "Worker".into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Worker".into(),
            params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            domain: Some(worker_domain),
            relation: None,
            mapping: None,
            family: None,
            binder: None,
        }),
    });

    let mut order_resolver = Resolver::new();
    let mut order_interner = Interner::new();
    let mut order_types = TypeTable::new();
    let skipped = order_resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("alpha".into(), alpha_iface), ("zeta".into(), zeta_iface)]),
            &mut order_interner,
            &mut order_types,
        )
        .expect("install forward-ordered interfaces");
    assert!(
        skipped.iter().any(|s| s.export == "BadLink"),
        "expected Phase 2c to skip alpha.BadLink for dangling zeta.Worker projection: {skipped:?}"
    );
    let alpha_ns = order_interner.intern("alpha");
    let bad_link_sym = order_interner.intern("BadLink");
    let bad_link_def = match order_resolver
        .imported_interfaces
        .file_interfaces
        .get(&alpha_ns)
        .and_then(|iface| iface.exports.get(&bad_link_sym))
    {
        Some(ImportedFileExport::Type(ty)) => ty.def_id.expect("BadLink def_id"),
        other => panic!("expected BadLink space shell, got {other:?}"),
    };
    assert!(
        order_types.space_domain(bad_link_def).is_none(),
        "invalid alpha.BadLink domain must be removed after Phase 2c rejection"
    );
}

#[test]
fn mapping_axis_roundtrip_validation_and_corrupt_ref_refusals() {
    use crate::file_interface::{
        InterfaceAppliedArg, InterfaceIndexSnapshot, InterfaceSpaceAxisDomain,
        InterfaceSpaceAxisValue, InterfaceSpaceDomain, InterfaceSpaceDomainAxis,
        InterfaceSpaceMapping, InterfaceSpacePredicateExpr, InterfaceSpacePredicateProjectionStep,
        InterfaceSpaceRef, import_space_domain_parts_with_identity, import_space_ref_with_identity,
    };
    use radix_types::{SpaceAxisDomain, SpaceRef};

    let alpha_id = module_identity("alpha");
    let zeta_id = module_identity("zeta");
    let named_space = |identity: &InterfaceLibraryIdentity, name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            kind_guessed: false,
            name: name.into(),
            identity: Some(identity.clone()),
        })
    };
    let space_export = |name: &str,
                        params: Vec<InterfaceGenericParam>,
                        is_derived: bool,
                        domain: Option<InterfaceSpaceDomain>,
                        mapping: Option<InterfaceSpaceMapping>| FileExport {
        name: name.into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: name.into(),
            params,
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived,
            domain,
            mapping,
            relation: None,
            family: None,
            binder: None,
        }),
    };
    let bit_domain = InterfaceSpaceDomain {
        type_param_names: vec![],
        axes: vec![InterfaceSpaceDomainAxis {
            name: "b".into(),
            origin: None,
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Bool),
            domain: InterfaceSpaceAxisDomain::Values(vec![
                InterfaceSpaceAxisValue::Bool(false),
                InterfaceSpaceAxisValue::Bool(true),
            ]),
            extent: InterfaceIndexSnapshot::Literal(2),
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: InterfaceSpacePredicateExpr::Value(InterfaceSpaceAxisValue::Bool(true)),
    };
    let axis_domain_for = |source: InterfaceSpaceRef| InterfaceSpaceDomain {
        type_param_names: vec![],
        axes: vec![InterfaceSpaceDomainAxis {
            name: "r".into(),
            origin: None,
            ty: InterfaceTypeSnapshot::Point(Box::new(source.clone())),
            domain: InterfaceSpaceAxisDomain::Space(source),
            extent: InterfaceIndexSnapshot::Unspecified,
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: InterfaceSpacePredicateExpr::Value(InterfaceSpaceAxisValue::Bool(true)),
    };

    let zeta_bit = named_space(&zeta_id, "Bit");
    let zeta_missing = named_space(&zeta_id, "Missing");
    let zeta_rule = named_space(&zeta_id, "Rule");
    let zeta_m2 = named_space(&zeta_id, "M2");
    let alpha_m1 = named_space(&alpha_id, "M1");
    let alpha_bad_rule = named_space(&alpha_id, "BadRule");
    let size_n = InterfaceGenericParam {
        name: "N".into(),
        kind: radix_syntax::GenericParamKind::Size,
        default: None,
        domain: None,
        domain_named: false,
    };

    let mut zeta_iface = FileInterface::new().with_identity(zeta_id.clone());
    zeta_iface.insert(space_export(
        "Bit",
        vec![],
        false,
        Some(bit_domain.clone()),
        None,
    ));
    zeta_iface.insert(space_export("Missing", vec![], false, None, None));
    zeta_iface.insert(space_export(
        "Rule",
        vec![],
        true,
        None,
        Some(InterfaceSpaceMapping {
            type_param_names: vec![],
            domain: zeta_bit.clone(),
            codomain: zeta_bit.clone(),
            alias: None,
        }),
    ));
    zeta_iface.insert(space_export(
        "GenMap",
        vec![size_n],
        true,
        None,
        Some(InterfaceSpaceMapping {
            type_param_names: vec!["N".into()],
            domain: zeta_bit.clone(),
            codomain: zeta_bit.clone(),
            alias: None,
        }),
    ));
    zeta_iface.insert(space_export(
        "M2",
        vec![],
        true,
        None,
        Some(InterfaceSpaceMapping {
            type_param_names: vec![],
            domain: alpha_m1.clone(),
            codomain: zeta_bit.clone(),
            alias: None,
        }),
    ));

    let mut alpha_iface = FileInterface::new().with_identity(alpha_id.clone());
    // Valid forward-ordered mapping-valued axis (`alpha` < `zeta`).
    alpha_iface.insert(space_export(
        "Config",
        vec![],
        false,
        Some(axis_domain_for(zeta_rule.clone())),
        None,
    ));
    // Valid inline mapping-valued axis.
    alpha_iface.insert(space_export(
        "InlineConfig",
        vec![],
        false,
        Some(axis_domain_for(InterfaceSpaceRef::Mapping {
            domain: Box::new(zeta_bit.clone()),
            codomain: Box::new(zeta_bit.clone()),
        })),
        None,
    ));
    // Invalid: inline mapping axis with dangling codomain operand.
    alpha_iface.insert(space_export(
        "BadInline",
        vec![],
        false,
        Some(axis_domain_for(InterfaceSpaceRef::Mapping {
            domain: Box::new(zeta_bit.clone()),
            codomain: Box::new(zeta_missing.clone()),
        })),
        None,
    ));
    // Invalid: mapping whose codomain is dangling, plus a config axis referencing it.
    alpha_iface.insert(space_export(
        "BadRule",
        vec![],
        true,
        None,
        Some(InterfaceSpaceMapping {
            type_param_names: vec![],
            domain: zeta_bit.clone(),
            codomain: zeta_missing.clone(),
            alias: None,
        }),
    ));
    alpha_iface.insert(space_export(
        "BadConfig",
        vec![],
        false,
        Some(axis_domain_for(alpha_bad_rule)),
        None,
    ));
    // Invalid: cross-namespace cycle alpha.M1 <-> zeta.M2 plus config axis using alpha.M1.
    alpha_iface.insert(space_export(
        "M1",
        vec![],
        true,
        None,
        Some(InterfaceSpaceMapping {
            type_param_names: vec![],
            domain: zeta_m2,
            codomain: zeta_bit.clone(),
            alias: None,
        }),
    ));
    alpha_iface.insert(space_export(
        "CycleConfig",
        vec![],
        false,
        Some(axis_domain_for(alpha_m1)),
        None,
    ));
    // Invalid: bogus projection into a mapping-valued axis.
    let mut bad_proj_domain = axis_domain_for(zeta_rule.clone());
    bad_proj_domain.predicate = InterfaceSpacePredicateExpr::Projection {
        axis: 0,
        steps: vec![InterfaceSpacePredicateProjectionStep::Axis {
            order: 0,
            name: "bogus".into(),
        }],
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Bool),
    };
    alpha_iface.insert(space_export(
        "BadProjection",
        vec![],
        false,
        Some(bad_proj_domain),
        None,
    ));
    // Invalid: unspecialized generic mapping used directly as coordinate axis.
    alpha_iface.insert(space_export(
        "BadGeneric",
        vec![],
        false,
        Some(axis_domain_for(named_space(&zeta_id, "GenMap"))),
        None,
    ));

    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("alpha".into(), alpha_iface), ("zeta".into(), zeta_iface)]),
            &mut interner,
            &mut types,
        )
        .expect("install forward-ordered mapping interfaces");

    let lookup_def = |ns: &str, name: &str, interner: &mut Interner| {
        let ns_sym = interner.intern(ns);
        let name_sym = interner.intern(name);
        match resolver
            .imported_interfaces
            .file_interfaces
            .get(&ns_sym)
            .and_then(|iface| iface.exports.get(&name_sym))
        {
            Some(ImportedFileExport::Type(ty)) => ty.def_id.expect("def_id"),
            other => panic!("expected {ns}.{name}, got {other:?}"),
        }
    };

    // Valid forward-ordered Config and InlineConfig survive Phase 2c with mapping axes intact.
    let cfg_def = lookup_def("alpha", "Config", &mut interner);
    let rule_def = lookup_def("zeta", "Rule", &mut interner);
    let bit_def = lookup_def("zeta", "Bit", &mut interner);
    let cfg_domain = types.space_domain(cfg_def).expect("alpha.Config domain");
    assert_eq!(
        cfg_domain.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(rule_def))
    );
    assert!(types.space_mapping(rule_def).is_some());
    let inline_def = lookup_def("alpha", "InlineConfig", &mut interner);
    let inline_domain = types
        .space_domain(inline_def)
        .expect("alpha.InlineConfig domain");
    assert_eq!(
        inline_domain.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Mapping {
            domain: Box::new(SpaceRef::Named(bit_def)),
            codomain: Box::new(SpaceRef::Named(bit_def)),
        })
    );

    // All corrupt, dangling, cyclic, generic, and bogus-projection exports are refused.
    for rejected in [
        "BadInline",
        "BadRule",
        "BadConfig",
        "M1",
        "M2",
        "CycleConfig",
        "BadProjection",
        "BadGeneric",
    ] {
        assert!(
            skipped.iter().any(|s| s.export == rejected),
            "expected {rejected} to be skipped by Phase 2c, got {skipped:?}"
        );
    }
    for bad_mapping in [("alpha", "BadRule"), ("alpha", "M1"), ("zeta", "M2")] {
        let def = lookup_def(bad_mapping.0, bad_mapping.1, &mut interner);
        assert!(
            types.space_mapping(def).is_none(),
            "{}.{} mapping must be removed",
            bad_mapping.0,
            bad_mapping.1
        );
    }
    for bad_domain in [
        "BadInline",
        "BadConfig",
        "CycleConfig",
        "BadProjection",
        "BadGeneric",
    ] {
        let def = lookup_def("alpha", bad_domain, &mut interner);
        assert!(
            types.space_domain(def).is_none(),
            "alpha.{bad_domain} domain must be removed"
        );
    }

    // Direct specialized mapping with wrong arity fails import validation immediately.
    let bad_spec = axis_domain_for(InterfaceSpaceRef::Specialize {
        base: Box::new(named_space(&zeta_id, "GenMap")),
        args: vec![
            InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Literal(2)),
            InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Literal(3)),
        ],
    });
    assert!(
        import_space_domain_parts_with_identity(
            &bad_spec,
            &mut types,
            &mut interner,
            &resolver,
            Some(&alpha_id),
        )
        .is_err()
    );

    // Equal operand identities propagate for Mapping; mismatched identities do not.
    let same_id_refine = InterfaceSpaceRef::Refine {
        base: Box::new(InterfaceSpaceRef::Mapping {
            domain: Box::new(zeta_bit.clone()),
            codomain: Box::new(zeta_bit.clone()),
        }),
        span: (1, 9),
        predicate: Some(Box::new(InterfaceSpacePredicateExpr::Value(
            InterfaceSpaceAxisValue::Bool(true),
        ))),
    };
    let imported_same = import_space_ref_with_identity(
        &same_id_refine,
        &mut types,
        &mut interner,
        Some(&resolver),
        None,
    )
    .expect("import same-identity mapping refine");
    let SpaceRef::Refine {
        span: same_span, ..
    } = imported_same
    else {
        panic!("expected Refine");
    };
    let matched_key = radix_types::ImportedSpaceRefinementKey {
        interface_identity: Some((
            zeta_id.provider.clone(),
            zeta_id.package.clone(),
            zeta_id.module_path.clone(),
        )),
        base: SpaceRef::Mapping {
            domain: Box::new(SpaceRef::Named(bit_def)),
            codomain: Box::new(SpaceRef::Named(bit_def)),
        },
        source_span: (1, 9),
        predicate: radix_types::SpacePredicateExpr::Value(radix_types::SpaceAxisValue::Bool(true)),
    };
    assert_eq!(
        types.imported_space_refinement(&matched_key),
        Some(same_span)
    );

    // Confirm valid Config domain reference check passes directly.
    let cfg_clone = types.space_domain(cfg_def).expect("cfg").clone();
    assert!(crate::file_interface::validate_space_domain_references(
        &cfg_clone, &mut types, false,
    ));
}

#[test]
fn field_consumer_import_rebinds_domain_preserves_contract_and_rejects_dangling_identities() {
    use crate::file_interface::{
        FileInterfaceError, InterfaceIndexSnapshot, InterfaceSpaceRef,
        import_interface_type_with_identity,
    };
    use crate::format_type::format_faber_type_for_locale;
    use crate::locale::LocalePack;
    use radix_syntax::FieldLayout;
    use radix_types::{AppliedArg, IndexExpr, SpaceRef, Type};

    let provider_id = InterfaceLibraryIdentity {
        provider: "pkg".into(),
        package: Some("fields".into()),
        module_path: vec!["grid".into()],
    };
    let named_space = |name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            kind_guessed: false,
            name: name.into(),
            identity: Some(provider_id.clone()),
        })
    };
    let space_export = |name: &str, params: Vec<InterfaceGenericParam>| FileExport {
        name: name.into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: name.into(),
            params,
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            domain: None,
            mapping: None,
            relation: None,
            family: None,
            binder: None,
        }),
    };
    let field_snapshot =
        |domain: InterfaceSpaceRef, layout: FieldLayout| InterfaceTypeSnapshot::Field {
            domain: Box::new(domain),
            element: Box::new(InterfaceTypeSnapshot::SizedNumeric(
                Primitive::Float,
                radix_types::NumericWidth::F32,
            )),
            layout,
        };
    let field_fn = |name: &str,
                    params: Vec<InterfaceCallableParam>,
                    ty: InterfaceTypeSnapshot,
                    mode: SemanticParamMode| FileExport {
        name: name.into(),
        kind: FileExportKind::Function(InterfaceCallable {
            type_params: params,
            params: vec![InterfaceParam {
                ty,
                mode,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ..plain_callable(InterfaceTypeSnapshot::Primitive(Primitive::Void))
        }),
    };
    let size_n = InterfaceGenericParam {
        name: "N".into(),
        kind: GenericParamKind::Size,
        default: None,
        domain: None,
        domain_named: false,
    };
    let size_n_callable = InterfaceCallableParam {
        name: "N".into(),
        kind: GenericParamKind::Size,
        constraint: InterfaceTypeParamConstraint::Any,
        default: None,
        domain: None,
        domain_named: false,
    };
    let generic_domain = InterfaceSpaceRef::Specialize {
        base: Box::new(named_space("Patch")),
        args: vec![crate::file_interface::InterfaceAppliedArg::Size(
            InterfaceIndexSnapshot::Param("N".into()),
        )],
    };

    let mut provider = FileInterface::new().with_identity(provider_id.clone());
    provider.insert(space_export("GridA", vec![]));
    provider.insert(space_export("Patch", vec![size_n.clone()]));
    provider.insert(FileExport {
        name: "Marker".into(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: vec![],
            name: "Marker".into(),
            params: vec![],
            fields: vec![],
            methods: vec![],
            annotation_contract: None,
        }),
    });
    provider.insert(field_fn(
        "consume_compact",
        vec![],
        field_snapshot(named_space("GridA"), FieldLayout::Compact),
        SemanticParamMode::Owned,
    ));
    provider.insert(field_fn(
        "consume_masked",
        vec![],
        field_snapshot(named_space("GridA"), FieldLayout::Masked),
        SemanticParamMode::Owned,
    ));
    provider.insert(field_fn(
        "consume_mut",
        vec![],
        field_snapshot(named_space("GridA"), FieldLayout::Compact),
        SemanticParamMode::MutRef,
    ));
    provider.insert(field_fn(
        "consume_generic",
        vec![size_n_callable],
        field_snapshot(generic_domain.clone(), FieldLayout::Masked),
        SemanticParamMode::Ref,
    ));

    // Serialized metadata carries only domain, element, and layout (no live handles).
    let json = serde_json::to_value(field_snapshot(named_space("GridA"), FieldLayout::Masked))
        .expect("serialize field snapshot");
    let obj = json["Field"].as_object().expect("field snapshot object");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["domain", "element", "layout"]);

    // Consumer already defines an unrelated local `GridA` space.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let local_name = interner.intern("GridA");
    let local_grid_def = resolver.fresh_def_id();
    let local_grid_ty = types.intern(Type::Space(local_grid_def));
    resolver.register_unbound_symbol(Symbol {
        def_id: local_grid_def,
        name: local_name,
        kind: SymbolKind::Space,
        ty: Some(local_grid_ty),
        mutable: false,
        span: Span::default(),
    });

    let mut interfaces = BTreeMap::new();
    interfaces.insert("grid".to_owned(), provider);
    let skipped = resolver
        .set_file_interfaces_from_snapshots(&interfaces, &mut interner, &mut types)
        .expect("install provider interface");
    assert!(
        skipped.is_empty(),
        "unexpected skipped exports: {skipped:?}"
    );

    let ns_sym = interner.intern("grid");
    let grid_a_sym = interner.intern("GridA");
    let imported_grid_a = resolver
        .namespace_file_type_def(ns_sym, grid_a_sym)
        .expect("rebound GridA def_id");
    assert_ne!(
        imported_grid_a, local_grid_def,
        "imported field domain must rebind to provider space, never local same-named space"
    );
    let patch_sym = interner.intern("Patch");
    let imported_patch = resolver
        .namespace_file_type_def(ns_sym, patch_sym)
        .expect("rebound Patch def_id");

    let mut check_fn =
        |name: &str, expected_mode: SemanticParamMode, expected_layout: FieldLayout| {
            let sym = interner.intern(name);
            let func = resolver
                .namespace_file_function(ns_sym, sym)
                .unwrap_or_else(|| panic!("expected imported function {name}"));
            assert_eq!(func.params.len(), 1);
            assert_eq!(func.params[0].mode, expected_mode);
            let Type::Field {
                domain,
                element,
                layout,
            } = types.get(func.params[0].ty)
            else {
                panic!("expected Type::Field on {name}");
            };
            assert_eq!(*layout, expected_layout);
            assert_eq!(
                types.get(*element),
                &Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
            );
            domain.clone()
        };

    assert_eq!(
        check_fn(
            "consume_compact",
            SemanticParamMode::Owned,
            FieldLayout::Compact
        ),
        SpaceRef::Named(imported_grid_a)
    );
    assert_eq!(
        check_fn(
            "consume_masked",
            SemanticParamMode::Owned,
            FieldLayout::Masked
        ),
        SpaceRef::Named(imported_grid_a)
    );
    assert_eq!(
        check_fn(
            "consume_mut",
            SemanticParamMode::MutRef,
            FieldLayout::Compact
        ),
        SpaceRef::Named(imported_grid_a)
    );
    let generic_sym = interner.intern("consume_generic");
    let generic_fn = resolver
        .namespace_file_function(ns_sym, generic_sym)
        .expect("expected imported generic function");
    assert_eq!(generic_fn.params[0].mode, SemanticParamMode::Ref);
    let generic_field_ty = generic_fn.params[0].ty;
    let Type::Field {
        domain: SpaceRef::Specialize { base, args },
        layout: FieldLayout::Masked,
        ..
    } = types.get(generic_field_ty)
    else {
        panic!("expected specialized masked field type");
    };
    assert_eq!(**base, SpaceRef::Named(imported_patch));
    assert!(matches!(
        args.as_slice(),
        [AppliedArg::Size(idx)] if matches!(types.get_index(*idx), IndexExpr::Param(sym) if interner.resolve(*sym) == "N")
    ));

    // Formatted generic field signatures retain their domain reference in both locales.
    let resolve_def = |def: DefId| {
        if def == imported_patch {
            "Patch".to_owned()
        } else {
            format!("Def{}", def.0)
        }
    };
    let en_pack = LocalePack::from_toml_path(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locale/en/pack.toml"),
    )
    .expect("en pack");
    let la_pack = LocalePack::from_toml_path(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locale/la/pack.toml"),
    )
    .expect("la pack");
    assert_eq!(
        format_faber_type_for_locale(
            generic_field_ty,
            &types,
            &interner,
            Some(&en_pack),
            &resolve_def
        ),
        "field<Patch<N>, f32, via masked>"
    );
    assert_eq!(
        format_faber_type_for_locale(
            generic_field_ty,
            &types,
            &interner,
            Some(&la_pack),
            &resolve_def
        ),
        "ager<Patch<N>, f32, via masked>"
    );

    // Dangling space identity is rejected rather than falling back to local `GridA` or `Missing`.
    let dangling = field_snapshot(named_space("Missing"), FieldLayout::Compact);
    assert!(matches!(
        import_interface_type_with_identity(
            &dangling,
            &mut types,
            &mut interner,
            &resolver,
            Some(&provider_id),
        ),
        Err(FileInterfaceError::NominalIdentityUnknown {
            kind: InterfaceNominalKind::Space,
            name,
        }) if name == "Missing"
    ));

    // Wrong-category nominal inside field domain is rejected.
    let wrong_kind = field_snapshot(
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Struct,
            kind_guessed: false,
            name: "Marker".into(),
            identity: Some(provider_id.clone()),
        }),
        FieldLayout::Compact,
    );
    assert!(matches!(
        import_interface_type_with_identity(
            &wrong_kind,
            &mut types,
            &mut interner,
            &resolver,
            Some(&provider_id),
        ),
        Err(FileInterfaceError::NominalTypeUnsupported {
            kind: InterfaceNominalKind::Space,
        })
    ));

    // Dangling base inside a specialized generic field domain is rejected.
    let dangling_generic = field_snapshot(
        InterfaceSpaceRef::Specialize {
            base: Box::new(named_space("MissingPatch")),
            args: vec![crate::file_interface::InterfaceAppliedArg::Size(
                InterfaceIndexSnapshot::Param("N".into()),
            )],
        },
        FieldLayout::Masked,
    );
    assert!(matches!(
        import_interface_type_with_identity(
            &dangling_generic,
            &mut types,
            &mut interner,
            &resolver,
            Some(&provider_id),
        ),
        Err(FileInterfaceError::NominalIdentityUnknown {
            kind: InterfaceNominalKind::Space,
            name,
        }) if name == "MissingPatch"
    ));
}

#[test]
fn relation_interface_roundtrip_and_corrupt_operand_refusals() {
    use crate::file_interface::{
        InterfaceIndexSnapshot, InterfaceSpaceAxisDomain, InterfaceSpaceAxisValue,
        InterfaceSpaceDomain, InterfaceSpaceDomainAxis, InterfaceSpaceMapping,
        InterfaceSpacePredicateExpr, InterfaceSpaceRef,
    };
    use radix_syntax::SpaceBinOp;
    use radix_types::{SpacePredicateBinOp, SpaceRef};

    let prov_id = module_identity("relprov");
    let peer_id = module_identity("relpeer");
    let named_space = |identity: &InterfaceLibraryIdentity, name: &str| {
        InterfaceSpaceRef::Named(InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            kind_guessed: false,
            name: name.into(),
            identity: Some(identity.clone()),
        })
    };
    let domain_for = |axis_name: &str, values: Vec<u64>| InterfaceSpaceDomain {
        type_param_names: vec![],
        axes: vec![InterfaceSpaceDomainAxis {
            name: axis_name.into(),
            origin: None,
            ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
            domain: InterfaceSpaceAxisDomain::Values(
                values
                    .into_iter()
                    .map(|v| InterfaceSpaceAxisValue::Int(i128::from(v)))
                    .collect(),
            ),
            extent: InterfaceIndexSnapshot::Literal(2),
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: InterfaceSpacePredicateExpr::Value(InterfaceSpaceAxisValue::Bool(true)),
    };
    let export_space = |name: &str,
                        params: Vec<InterfaceGenericParam>,
                        domain: Option<InterfaceSpaceDomain>,
                        mapping: Option<InterfaceSpaceMapping>,
                        relation: Option<InterfaceSpaceRef>| FileExport {
        name: name.into(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: name.into(),
            params,
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: domain.is_none(),
            domain,
            mapping,
            relation,
            family: None,
            binder: None,
        }),
    };
    let a = named_space(&prov_id, "A");
    let b = named_space(&prov_id, "B");
    let bit = named_space(&prov_id, "Bit");
    let missing = named_space(&prov_id, "Missing");
    let refined_pred = |axis: u32, rhs: i128| InterfaceSpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::NotEq,
        lhs: Box::new(InterfaceSpacePredicateExpr::Axis(axis)),
        rhs: Box::new(InterfaceSpacePredicateExpr::Value(
            InterfaceSpaceAxisValue::Int(rhs),
        )),
    };
    let a_refined = InterfaceSpaceRef::Refine {
        base: Box::new(a.clone()),
        span: (10, 24),
        predicate: Some(Box::new(refined_pred(0, 1))),
    };

    let mut prov = FileInterface::new().with_identity(prov_id.clone());
    prov.insert(export_space(
        "A",
        vec![],
        Some(domain_for("x", vec![0, 1, 2])),
        None,
        None,
    ));
    prov.insert(export_space(
        "B",
        vec![],
        Some(domain_for("y", vec![0, 1])),
        None,
        None,
    ));
    prov.insert(export_space(
        "Bit",
        vec![],
        Some(domain_for("v", vec![0, 1])),
        None,
        None,
    ));
    // Valid relations: repeated, swapped, refined, and alias.
    prov.insert(export_space(
        "SelfRel",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(a.clone()),
            right: Box::new(a.clone()),
        }),
    ));
    prov.insert(export_space(
        "AB",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(a.clone()),
            right: Box::new(b.clone()),
        }),
    ));
    prov.insert(export_space(
        "BA",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(b.clone()),
            right: Box::new(a.clone()),
        }),
    ));
    prov.insert(export_space(
        "RefinedAB",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(a_refined.clone()),
            right: Box::new(b.clone()),
        }),
    ));
    prov.insert(export_space(
        "AliasAB",
        vec![],
        None,
        None,
        Some(named_space(&prov_id, "AB")),
    ));
    // Representation mapping (must remain distinct from relation).
    prov.insert(export_space(
        "RepMap",
        vec![],
        None,
        Some(InterfaceSpaceMapping {
            type_param_names: vec![],
            domain: InterfaceSpaceRef::Binary {
                left: Box::new(a.clone()),
                op: SpaceBinOp::Product,
                right: Box::new(b.clone()),
            },
            codomain: bit.clone(),
            alias: None,
        }),
        None,
    ));
    // Corrupt relation exports.
    prov.insert(export_space(
        "BadMappingInRel",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Mapping {
            domain: Box::new(InterfaceSpaceRef::Binary {
                left: Box::new(a.clone()),
                op: SpaceBinOp::Product,
                right: Box::new(b.clone()),
            }),
            codomain: Box::new(bit.clone()),
        }),
    ));
    prov.insert(export_space(
        "BadPlainInRel",
        vec![],
        None,
        None,
        Some(a.clone()),
    ));
    prov.insert(export_space(
        "BadMissingEndpoint",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(a.clone()),
            right: Box::new(missing),
        }),
    ));
    prov.insert(export_space(
        "BadMissingPredicate",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(InterfaceSpaceRef::Refine {
                base: Box::new(a.clone()),
                span: (1, 9),
                predicate: None,
            }),
            right: Box::new(b.clone()),
        }),
    ));
    prov.insert(export_space(
        "BadBothMapping",
        vec![],
        None,
        Some(InterfaceSpaceMapping {
            type_param_names: vec![],
            domain: a.clone(),
            codomain: b.clone(),
            alias: None,
        }),
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(a.clone()),
            right: Box::new(b.clone()),
        }),
    ));
    prov.insert(export_space(
        "BadBothDomain",
        vec![],
        Some(domain_for("z", vec![0, 1])),
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(a.clone()),
            right: Box::new(b.clone()),
        }),
    ));
    prov.insert(export_space(
        "BadParams",
        vec![InterfaceGenericParam {
            name: "N".into(),
            kind: radix_syntax::GenericParamKind::Size,
            default: None,
            domain: None,
            domain_named: false,
        }],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(a.clone()),
            right: Box::new(b.clone()),
        }),
    ));
    prov.insert(export_space(
        "BadRefinedAxis",
        vec![],
        None,
        None,
        Some(InterfaceSpaceRef::Relation {
            left: Box::new(InterfaceSpaceRef::Refine {
                base: Box::new(a.clone()),
                span: (5, 19),
                predicate: Some(Box::new(refined_pred(99, 1))),
            }),
            right: Box::new(b.clone()),
        }),
    ));
    prov.insert(export_space(
        "RelCycleA",
        vec![],
        None,
        None,
        Some(named_space(&peer_id, "RelCycleB")),
    ));

    let mut peer = FileInterface::new().with_identity(peer_id.clone());
    peer.insert(export_space(
        "RelCycleB",
        vec![],
        None,
        None,
        Some(named_space(&prov_id, "RelCycleA")),
    ));

    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("relprov".into(), prov), ("relpeer".into(), peer)]),
            &mut interner,
            &mut types,
        )
        .expect("install relation interfaces");

    let lookup_def = |ns: &str, name: &str, interner: &mut Interner| {
        let ns_sym = interner.intern(ns);
        let name_sym = interner.intern(name);
        match resolver
            .imported_interfaces
            .file_interfaces
            .get(&ns_sym)
            .and_then(|iface| iface.exports.get(&name_sym))
        {
            Some(ImportedFileExport::Type(ty)) => ty.def_id.expect("def_id"),
            other => panic!("expected {ns}.{name}, got {other:?}"),
        }
    };

    let a_def = lookup_def("relprov", "A", &mut interner);
    let b_def = lookup_def("relprov", "B", &mut interner);
    let self_def = lookup_def("relprov", "SelfRel", &mut interner);
    let ab_def = lookup_def("relprov", "AB", &mut interner);
    let ba_def = lookup_def("relprov", "BA", &mut interner);
    let refined_def = lookup_def("relprov", "RefinedAB", &mut interner);
    let alias_def = lookup_def("relprov", "AliasAB", &mut interner);
    let rep_def = lookup_def("relprov", "RepMap", &mut interner);

    assert_eq!(
        types.space_relation(self_def),
        Some(&SpaceRef::Relation {
            left: Box::new(SpaceRef::Named(a_def)),
            right: Box::new(SpaceRef::Named(a_def)),
        })
    );
    assert_eq!(
        types.space_relation(ab_def),
        Some(&SpaceRef::Relation {
            left: Box::new(SpaceRef::Named(a_def)),
            right: Box::new(SpaceRef::Named(b_def)),
        })
    );
    assert_eq!(
        types.space_relation(ba_def),
        Some(&SpaceRef::Relation {
            left: Box::new(SpaceRef::Named(b_def)),
            right: Box::new(SpaceRef::Named(a_def)),
        })
    );
    assert_ne!(types.space_relation(ab_def), types.space_relation(ba_def));
    assert_eq!(
        types.space_relation(alias_def),
        Some(&SpaceRef::Named(ab_def))
    );
    assert!(types.space_mapping(ab_def).is_none());
    assert!(types.space_relation(rep_def).is_none());
    assert!(types.space_mapping(rep_def).is_some());

    let Some(SpaceRef::Relation { left, right }) = types.space_relation(refined_def) else {
        panic!("expected RefinedAB relation");
    };
    assert_eq!(right.as_ref(), &SpaceRef::Named(b_def));
    let SpaceRef::Refine { base, span } = left.as_ref() else {
        panic!("expected refined left endpoint");
    };
    assert_eq!(base.as_ref(), &SpaceRef::Named(a_def));
    assert!(
        types.space_refinement(*span).is_some(),
        "refined endpoint predicate must survive import"
    );

    for rejected in [
        "BadMappingInRel",
        "BadPlainInRel",
        "BadMissingEndpoint",
        "BadMissingPredicate",
        "BadBothMapping",
        "BadBothDomain",
        "BadParams",
        "BadRefinedAxis",
        "RelCycleA",
        "RelCycleB",
    ] {
        assert!(
            skipped.iter().any(|s| s.export == rejected),
            "expected corrupt relation export {rejected} to be skipped, got {skipped:?}"
        );
        let ns = if rejected == "RelCycleB" {
            "relpeer"
        } else {
            "relprov"
        };
        let def = lookup_def(ns, rejected, &mut interner);
        assert!(
            types.space_relation(def).is_none(),
            "corrupt relation export {rejected} must not remain registered"
        );
        if rejected == "BadBothMapping" {
            assert!(
                types.space_mapping(def).is_none(),
                "mixed relation+mapping export must not register mapping"
            );
        }
    }
}

#[test]
fn family_binders_isolate_shadowed_consumers_and_reject_unbound_indices() {
    use crate::file_interface::{
        InterfaceAppliedArg, InterfaceGenericParam, InterfaceIndexSnapshot,
        InterfaceLibraryIdentity, InterfaceNominalKind, InterfaceNominalType, InterfaceSpaceFamily,
        InterfaceSpaceFamilyParam, InterfaceSpaceRef, InterfaceSpaceValueParam,
        import_space_ref_with_params, validate_interface_space_ref_binders,
        validate_space_export_witnesses,
    };
    use radix_syntax::{GenericParamKind, SpaceBinderOp, SpaceParamKind};
    use radix_types::SpaceRef;

    let prov_id = InterfaceLibraryIdentity {
        provider: "fam".into(),
        package: Some("fam".into()),
        module_path: vec!["family".into()],
    };
    let make_worker = |space_param: &str, point_param: &str, value_param: &str| {
        let mut iface = FileInterface::new().with_identity(prov_id.clone());
        let worker_nom = InterfaceNominalType {
            kind: InterfaceNominalKind::Space,
            name: "Worker".into(),
            identity: Some(prov_id.clone()),
            kind_guessed: false,
        };
        let params = vec![
            InterfaceGenericParam::new(space_param, GenericParamKind::Type),
            InterfaceGenericParam::new(point_param, GenericParamKind::Type),
            InterfaceGenericParam::new("MaxSlots", GenericParamKind::Size),
        ];
        let witness_kinds = vec![
            Some(SpaceParamKind::Space),
            Some(SpaceParamKind::Point),
            None,
        ];
        let value_params = vec![InterfaceSpaceValueParam {
            name: value_param.into(),
            ty: InterfaceTypeSnapshot::Point(Box::new(InterfaceSpaceRef::Param { index: 0 })),
            used: true,
        }];
        iface.insert(FileExport {
            name: "Worker".into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: "Worker".into(),
                params,
                witness_kinds,
                value_params: value_params.clone(),
                axes: vec![],
                methods: vec![],
                is_derived: false,
                domain: None,
                mapping: None,
                relation: None,
                family: Some(InterfaceSpaceFamily {
                    root: worker_nom.clone(),
                    partial_args: vec![],
                    params: vec![
                        InterfaceSpaceFamilyParam {
                            name: space_param.into(),
                            kind: Some(SpaceParamKind::Space),
                            is_size: false,
                        },
                        InterfaceSpaceFamilyParam {
                            name: point_param.into(),
                            kind: Some(SpaceParamKind::Point),
                            is_size: false,
                        },
                        InterfaceSpaceFamilyParam {
                            name: "MaxSlots".into(),
                            kind: None,
                            is_size: true,
                        },
                    ],
                    value_params: value_params.clone(),
                    constant_domain: None,
                    dependent_domain: None,
                }),
                binder: None,
            }),
        });
        iface.insert(FileExport {
            name: "Staff".into(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name: "Staff".into(),
                params: vec![
                    InterfaceGenericParam::new(space_param, GenericParamKind::Type),
                    InterfaceGenericParam::new(point_param, GenericParamKind::Type),
                ],
                witness_kinds: vec![Some(SpaceParamKind::Space), Some(SpaceParamKind::Point)],
                value_params: value_params.clone(),
                axes: vec![],
                methods: vec![],
                is_derived: true,
                domain: None,
                mapping: None,
                relation: None,
                family: Some(InterfaceSpaceFamily {
                    root: worker_nom,
                    partial_args: vec![InterfaceAppliedArg::Size(InterfaceIndexSnapshot::Literal(
                        8,
                    ))],
                    params: vec![
                        InterfaceSpaceFamilyParam {
                            name: space_param.into(),
                            kind: Some(SpaceParamKind::Space),
                            is_size: false,
                        },
                        InterfaceSpaceFamilyParam {
                            name: point_param.into(),
                            kind: Some(SpaceParamKind::Point),
                            is_size: false,
                        },
                    ],
                    value_params,
                    constant_domain: None,
                    dependent_domain: None,
                }),
                binder: None,
            }),
        });
        iface
    };

    // Two consumers each declare their own local `space T` shadowing the provider's param name.
    let provider_iface = make_worker("T", "P", "team");
    let mut consumer_space_defs = Vec::new();
    for consumer_label in ["consumer_a", "consumer_b"] {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let mut resolver = Resolver::new();
        let t_sym = interner.intern("T");
        let local_t = resolver.fresh_def_id();
        resolver
            .define(Symbol {
                def_id: local_t,
                name: t_sym,
                kind: SymbolKind::Space,
                ty: None,
                mutable: false,
                span: Span::default(),
            })
            .expect(consumer_label);
        resolver.ensure_space_metadata(local_t);
        let mut ifaces = BTreeMap::new();
        ifaces.insert("fam".to_owned(), provider_iface.clone());
        let skipped = resolver
            .set_file_interfaces_from_snapshots(&ifaces, &mut interner, &mut types)
            .expect(consumer_label);
        assert!(skipped.is_empty(), "{consumer_label} skipped: {skipped:?}");

        let lookup_def = |resolver: &Resolver, interner: &mut Interner, name: &str| {
            let ns = interner.intern("fam");
            let name_sym = interner.intern(name);
            match resolver
                .imported_interfaces
                .file_interfaces
                .get(&ns)
                .and_then(|iface| iface.exports.get(&name_sym))
            {
                Some(ImportedFileExport::Type(ty)) => ty.def_id.expect("def_id"),
                other => panic!("expected fam.{name}, got {other:?}"),
            }
        };
        let worker_def = lookup_def(&resolver, &mut interner, "Worker");
        assert_eq!(
            resolver.space_witness_kinds(worker_def),
            Some(
                [
                    Some(SpaceParamKind::Space),
                    Some(SpaceParamKind::Point),
                    None,
                ]
                .as_slice()
            )
        );
        let spec = types.space_family(worker_def).expect("Worker family spec");
        assert_ne!(
            spec.params[0].def_id, local_t,
            "{consumer_label}: imported family witness param must not bind to consumer's shadowed `space T`"
        );
        assert_eq!(
            types.get(spec.value_params[0].ty),
            &Type::Point(SpaceRef::Named(spec.params[0].def_id)),
            "{consumer_label}: value param type must reference the fresh witness DefId"
        );
        let staff_def = lookup_def(&resolver, &mut interner, "Staff");
        let staff_spec = types.space_family(staff_def).expect("Staff family spec");
        assert_eq!(staff_spec.root_def_id, worker_def);
        assert_eq!(staff_spec.partial_args.len(), 1);
        assert_ne!(staff_spec.params[0].def_id, local_t);
        consumer_space_defs.push((local_t, spec.params[0].def_id));
    }
    assert_eq!(consumer_space_defs.len(), 2);

    // Reject unbound positional parameter index and unbound De Bruijn binder depth.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let unbound_param = InterfaceSpaceRef::Param { index: 3 };
    assert!(matches!(
        import_space_ref_with_params(
            &unbound_param,
            &mut types,
            &mut interner,
            Some(&resolver),
            None,
            &[]
        ),
        Err(crate::file_interface::FileInterfaceError::UnboundFamilyBinder { index: 3 })
    ));
    let unbound_binder = InterfaceSpaceRef::Binder {
        op: SpaceBinderOp::Sum,
        domain: Box::new(InterfaceSpaceRef::Param { index: 0 }),
        body: Box::new(InterfaceSpaceRef::BinderVar { depth: 1 }),
        span: (0, 10),
    };
    assert!(matches!(
        validate_interface_space_ref_binders(&unbound_binder, 1, 0),
        Err(crate::file_interface::FileInterfaceError::UnboundFamilyBinder { index: 1 })
    ));
    let valid_binder = InterfaceSpaceRef::Binder {
        op: SpaceBinderOp::Product,
        domain: Box::new(InterfaceSpaceRef::Param { index: 0 }),
        body: Box::new(InterfaceSpaceRef::BinderVar { depth: 0 }),
        span: (0, 10),
    };
    assert!(validate_interface_space_ref_binders(&valid_binder, 1, 0).is_ok());

    // Reject invalid witness_kinds metadata (arity mismatch or witness on a Size param).
    assert!(matches!(
        validate_space_export_witnesses(
            &[InterfaceGenericParam::new("N", GenericParamKind::Size)],
            &[Some(SpaceParamKind::Space)],
        ),
        Err(crate::file_interface::FileInterfaceError::InvalidWitnessKinds)
    ));
    assert!(matches!(
        validate_space_export_witnesses(
            &[InterfaceGenericParam::new("T", GenericParamKind::Type)],
            &[],
        ),
        Ok(())
    ));
    assert!(matches!(
        validate_space_export_witnesses(
            &[InterfaceGenericParam::new("T", GenericParamKind::Type)],
            &[Some(SpaceParamKind::Space), None],
        ),
        Err(crate::file_interface::FileInterfaceError::InvalidWitnessKinds)
    ));
}
