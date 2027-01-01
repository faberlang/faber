//! Comprehensive package-generation pass validation tests for [`crate::pass_package`].

use std::collections::BTreeMap;

use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirField, HirId, HirItem, HirItemKind, HirLiteral,
    HirParam, HirParamMode, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    DefId, FuncSig, NumericWidth, ParamType, Primitive, SemanticParamMode, Type, TypeId,
    TypeTableSnapshot, USER_DEF_ID_BASE,
};

use crate::artifact::{
    FileExportSnapshot, FileInterfaceSnapshot, FunctionFactTableWire, FunctionFactWire,
    HirArtifact, InterfaceLibraryIdentityWire, ProviderCarriageEntryWire, ProviderUnitWire,
};
use crate::emitter_package::{EmitterImport, EmitterModule, EmitterPackage, EmitterProvider};
use crate::pass_package::{
    PackagePassDelta, PassPackageCandidate, PassPackageError, PassPackageErrorKind,
    validate_pass_package, validate_pass_package_artifacts, validate_pass_package_documents,
    validate_pass_package_with_loader,
};
use crate::pass_result::{AdmittedPassDelta, PassStageContext};
use crate::test_support::text_stub_artifact;
use crate::{ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap, encode_sexp};

fn push_type(snapshot: &TypeTableSnapshot, ty: Type) -> (TypeTableSnapshot, TypeId) {
    let mut types = snapshot.types().to_vec();
    let id = TypeId(u32::try_from(types.len()).expect("type table fits u32"));
    types.push(ty);
    let updated = TypeTableSnapshot::from_parts(
        types,
        snapshot.indices().to_vec(),
        snapshot.unspecified_shape(),
        snapshot.next_index_var(),
        snapshot.authored_bits(),
        snapshot.authored_page_width(),
    )
    .with_assoc_size_value_indices(snapshot.assoc_size_value_indices().to_vec())
    .with_forwarded_builtin_policy_words(snapshot.forwarded_builtin_policy_words().to_vec());
    (updated, id)
}

fn intern(artifact: &mut HirArtifact, name: &str) -> Symbol {
    if let Some(pos) = artifact.interner.iter().position(|entry| entry == name) {
        return Symbol(u32::try_from(pos).expect("interner fits u32"));
    }
    let idx = u32::try_from(artifact.interner.len()).expect("interner fits u32");
    artifact.interner.push(name.to_owned());
    Symbol(idx)
}

fn sha_fill(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn stage_ctx() -> PassStageContext {
    PassStageContext::for_stage(
        1,
        "pkg-const-fold",
        "external:/usr/local/bin/faber-pkg-pass",
    )
}

fn empty_interface(identity: InterfaceLibraryIdentityWire) -> FileInterfaceSnapshot {
    FileInterfaceSnapshot {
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
        identity: Some(identity),
        shader_contract_roles: Vec::new(),
        module_deprecation: None,
        deprecated: Vec::new(),
        deprecated_members: Vec::new(),
    }
}

fn i32_func_artifact(
    relative_path: &str,
    content_hash: &str,
    fn_name: &str,
    literal_value: u64,
    local_def_id: DefId,
) -> HirArtifact {
    let mut artifact = text_stub_artifact();
    artifact.source_identity.relative_path = relative_path.to_owned();
    artifact.source_identity.content_hash = content_hash.to_owned();

    let fn_sym = intern(&mut artifact, fn_name);
    let (types, i32_ty) = push_type(
        &artifact.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
    );
    artifact.types = types;

    artifact.hir.items[0].id = HirId(0);
    artifact.hir.items[0].def_id = local_def_id;
    artifact.hir.items[0].span = Span::new(10, 48);
    artifact.kernel_eligibility.functions = vec![(
        local_def_id,
        crate::FunctionEligibilityWire {
            status: crate::EligibilityStatusWire::Unproven,
            reasons: vec![crate::EligibilityReasonWire::MissingBody],
            dependencies: Vec::new(),
        },
    )];

    let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind else {
        panic!("expected function item");
    };
    func.name = fn_sym;
    func.ret_ty = Some(i32_ty);
    func.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(10),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(HirLiteral::Int(literal_value)),
                ty: Some(i32_ty),
                span: Span::new(31, 43),
            })),
            span: Span::new(24, 44),
        }],
        None,
        Span::new(20, 47),
    ));
    artifact
}

fn set_first_return_literal(artifact: &mut HirArtifact, new_value: u64) {
    let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = func.body.as_mut().expect("function body");
    let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind else {
        panic!("return statement");
    };
    expr.kind = HirExpressionKind::Literal(HirLiteral::Int(new_value));
}

fn attach_local_import_interface(
    consumer: &mut HirArtifact,
    binding: &str,
    owner_segments: &[&str],
    exported_fn_name: &str,
    ext_struct_def: Option<(&str, DefId)>,
) {
    let ns_sym = intern(consumer, binding);
    let fn_sym = intern(consumer, exported_fn_name);
    let ret_ty = if let Some((_, ext_def)) = ext_struct_def {
        let (types, ty) = push_type(&consumer.types, Type::Struct(ext_def));
        consumer.types = types;
        ty
    } else {
        let (types, ty) = push_type(
            &consumer.types,
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        );
        consumer.types = types;
        ty
    };

    let mut iface = empty_interface(InterfaceLibraryIdentityWire {
        provider: binding.to_owned(),
        package: None,
        module_path: owner_segments.iter().map(|s| (*s).to_owned()).collect(),
    });
    iface.exports.push((
        fn_sym,
        FileExportSnapshot::Function(FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret: ret_ty,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    ));
    consumer.resolver.file_interfaces.push((ns_sym, iface));
}

fn add_struct_item(artifact: &mut HirArtifact, struct_name: &str, def_id: DefId, hir_id: HirId) {
    let name_sym = intern(artifact, struct_name);
    let field_sym = intern(artifact, "value");
    let (types, i32_ty) = push_type(
        &artifact.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
    );
    artifact.types = types;
    artifact.hir.items.push(HirItem {
        id: hir_id,
        def_id,
        annotations: Vec::new(),
        kind: HirItemKind::Struct(HirStruct {
            name: name_sym,
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: DefId(def_id.0 + 1),
                name: field_sym,
                ty: i32_ty,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: Span::new(50, 60),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: Span::new(49, 65),
    });
}

#[derive(Clone)]
struct TwoModuleFixture {
    package: EmitterPackage,
    units: Vec<HirArtifact>,
    external_defs: BTreeMap<String, ExternalDefinitionMap>,
}

fn two_module_fixture() -> TwoModuleFixture {
    // Deliberately collide module-local DefId(USER_DEF_ID_BASE + 1) and HirId(0, 10, 11)
    // across both `main` and `helper`, while `main` imports `helper`'s `Node` struct via an
    // external `DefId(USER_DEF_ID_BASE + 500)`.
    let colliding_local_def = DefId(USER_DEF_ID_BASE + 1);
    let ext_node_def = DefId(USER_DEF_ID_BASE + 500);

    let mut helper = i32_func_artifact(
        "src/helper.fab",
        &sha_fill('1'),
        "compute",
        10,
        colliding_local_def,
    );
    add_struct_item(&mut helper, "Node", DefId(USER_DEF_ID_BASE + 2), HirId(20));

    let mut main = i32_func_artifact(
        "src/main.fab",
        &sha_fill('2'),
        "main",
        0,
        colliding_local_def,
    );
    attach_local_import_interface(
        &mut main,
        "helper",
        &["helper"],
        "compute",
        Some(("Node", ext_node_def)),
    );

    let package = EmitterPackage {
        version: 1,
        manifest: Some("[package]\nname = \"two_mod\"\n".to_owned()),
        entry: Some("src/main.fab".to_owned()),
        device: None,
        test_focus: None,
        modules: vec![
            EmitterModule {
                source: "src/main.fab".to_owned(),
                segments: vec!["main".to_owned()],
                document: "module-0.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "helper".to_owned(),
                    source: "src/helper.fab".to_owned(),
                }],
                providers: vec![EmitterProvider {
                    binding: "io".to_owned(),
                    selective: false,
                    provider: "norma".to_owned(),
                    module: vec!["io".to_owned()],
                    visibility: "public".to_owned(),
                }],
                module_digest: Some(sha_fill('a')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/helper.fab".to_owned(),
                segments: vec!["helper".to_owned()],
                document: "module-1.fab".to_owned(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: Some(sha_fill('b')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
        ],
    };

    let mut main_ext = ExternalDefinitionMap::new();
    main_ext
        .insert(
            ext_node_def,
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "src/helper.fab".to_owned(),
                target: "struct:Node".to_owned(),
            },
        )
        .expect("valid external struct");
    let mut external_defs = BTreeMap::new();
    external_defs.insert("src/main.fab".to_owned(), main_ext);

    TwoModuleFixture {
        package,
        units: vec![main, helper],
        external_defs,
    }
}

struct DiamondFixture {
    package: EmitterPackage,
    units: Vec<HirArtifact>,
    external_defs: BTreeMap<String, ExternalDefinitionMap>,
}

fn four_module_diamond_fixture() -> DiamondFixture {
    // Diamond: entry -> {left, right} -> base.
    // All four modules use the SAME colliding local DefId(USER_DEF_ID_BASE + 1) and HirIds,
    // and left, right, and base all define a function named `compute` with different meanings.
    let colliding_local_def = DefId(USER_DEF_ID_BASE + 1);
    let ext_base_struct = DefId(USER_DEF_ID_BASE + 700);
    let ext_left_fn = DefId(USER_DEF_ID_BASE + 701);
    let ext_right_fn = DefId(USER_DEF_ID_BASE + 702);

    let mut base = i32_func_artifact(
        "src/base.fab",
        &sha_fill('3'),
        "compute",
        5,
        colliding_local_def,
    );
    add_struct_item(
        &mut base,
        "BasePayload",
        DefId(USER_DEF_ID_BASE + 2),
        HirId(20),
    );

    let mut left = i32_func_artifact(
        "src/left.fab",
        &sha_fill('4'),
        "compute",
        11,
        colliding_local_def,
    );
    attach_local_import_interface(
        &mut left,
        "base",
        &["base"],
        "compute",
        Some(("BasePayload", ext_base_struct)),
    );

    let mut right = i32_func_artifact(
        "src/right.fab",
        &sha_fill('5'),
        "compute",
        22,
        colliding_local_def,
    );
    attach_local_import_interface(
        &mut right,
        "base",
        &["base"],
        "compute",
        Some(("BasePayload", ext_base_struct)),
    );

    let mut entry = i32_func_artifact(
        "src/entry.fab",
        &sha_fill('6'),
        "main",
        0,
        colliding_local_def,
    );
    attach_local_import_interface(&mut entry, "left", &["left"], "compute", None);
    attach_local_import_interface(&mut entry, "right", &["right"], "compute", None);
    // Entry also carries a transitive type reference to `BasePayload` from `base`.
    let (entry_types, _) = push_type(&entry.types, Type::Struct(ext_base_struct));
    entry.types = entry_types;
    // Entry calls `left.compute` and `right.compute` using external DefIds.
    let HirItemKind::Function(entry_fn) = &mut entry.hir.items[0].kind else {
        panic!("entry fn");
    };
    let body = entry_fn.body.as_mut().expect("entry body");
    body.statements.push(HirStatement {
        id: HirId(30),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(31),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(32),
                    kind: HirExpressionKind::Path(ext_left_fn),
                    ty: None,
                    span: Span::new(35, 40),
                }),
                Vec::new(),
                Vec::new(),
                Some(ext_left_fn),
            ),
            ty: None,
            span: Span::new(35, 42),
        }),
        span: Span::new(35, 43),
    });
    body.statements.push(HirStatement {
        id: HirId(33),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(34),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(35),
                    kind: HirExpressionKind::Path(ext_right_fn),
                    ty: None,
                    span: Span::new(44, 49),
                }),
                Vec::new(),
                Vec::new(),
                Some(ext_right_fn),
            ),
            ty: None,
            span: Span::new(44, 51),
        }),
        span: Span::new(44, 52),
    });

    let package = EmitterPackage {
        version: 1,
        manifest: None,
        entry: Some("src/entry.fab".to_owned()),
        device: None,
        test_focus: None,
        modules: vec![
            EmitterModule {
                source: "src/entry.fab".to_owned(),
                segments: vec!["entry".to_owned()],
                document: "module-0.fab".to_owned(),
                imports: vec![
                    EmitterImport {
                        binding: "left".to_owned(),
                        source: "src/left.fab".to_owned(),
                    },
                    EmitterImport {
                        binding: "right".to_owned(),
                        source: "src/right.fab".to_owned(),
                    },
                ],
                providers: Vec::new(),
                module_digest: Some(sha_fill('c')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/left.fab".to_owned(),
                segments: vec!["left".to_owned()],
                document: "module-1.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "base".to_owned(),
                    source: "src/base.fab".to_owned(),
                }],
                providers: Vec::new(),
                module_digest: Some(sha_fill('d')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/right.fab".to_owned(),
                segments: vec!["right".to_owned()],
                document: "module-2.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "base".to_owned(),
                    source: "src/base.fab".to_owned(),
                }],
                providers: Vec::new(),
                module_digest: Some(sha_fill('e')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/base.fab".to_owned(),
                segments: vec!["base".to_owned()],
                document: "module-3.fab".to_owned(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: Some(sha_fill('f')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
        ],
    };

    let mut base_ref = ExternalDefinitionMap::new();
    base_ref
        .insert(
            ext_base_struct,
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "base".to_owned(),
                target: "struct:BasePayload".to_owned(),
            },
        )
        .expect("insert");

    let mut entry_ext = base_ref.clone();
    entry_ext
        .insert(
            ext_left_fn,
            ExternalDefExpectation {
                kind: ExternalDefKind::Function,
                provider: "left".to_owned(),
                target: "fn:compute".to_owned(),
            },
        )
        .expect("insert left");
    entry_ext
        .insert(
            ext_right_fn,
            ExternalDefExpectation {
                kind: ExternalDefKind::Function,
                provider: "right".to_owned(),
                target: "fn:compute".to_owned(),
            },
        )
        .expect("insert right");

    let mut external_defs = BTreeMap::new();
    external_defs.insert("src/entry.fab".to_owned(), entry_ext);
    external_defs.insert("src/left.fab".to_owned(), base_ref.clone());
    external_defs.insert("src/right.fab".to_owned(), base_ref);

    DiamondFixture {
        package,
        units: vec![entry, left, right, base],
        external_defs,
    }
}

fn frame_sexp(artifact: &HirArtifact) -> String {
    format!(
        "+++ toml\npass = \"pkg\"\n+++ sexp hir\n{}\n",
        encode_sexp(artifact).expect("encode artifact")
    )
}

fn assert_error_names_module(
    err: &PassPackageError,
    expected_kind: PassPackageErrorKind,
    expected_module: &str,
) {
    assert_eq!(err.kind, expected_kind, "unexpected error kind: {err}");
    assert_eq!(
        err.module_id.as_deref(),
        Some(expected_module),
        "unexpected module_id in error: {err}"
    );
    let rendered = err.to_string();
    assert!(
        rendered.contains(expected_module),
        "rendered error `{rendered}` must name `{expected_module}`"
    );
}

#[test]
fn pass_package_two_module_identity_and_reordered_units_round_trip() {
    let fixture = two_module_fixture();
    let prev_pkg_snapshot = fixture.package.clone();
    let prev_units_snapshot = fixture.units.clone();
    let stage = stage_ctx();

    // 1. In-process artifact identity pass (via validate_pass_package_artifacts and PassPackageCandidate).
    let validated_via_cand = validate_pass_package(
        &fixture.package,
        &fixture.units,
        PassPackageCandidate::from_artifacts(fixture.package.clone(), fixture.units.clone()),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect("two-module candidate identity validates");
    assert_eq!(validated_via_cand.delta, PackagePassDelta::Identity);

    let validated_art = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect("two-module identity artifact pass validates");
    assert_eq!(validated_art.delta, PackagePassDelta::Identity);
    assert_eq!(validated_art.package, fixture.package);
    assert_eq!(validated_art.units.len(), 2);
    assert_eq!(
        validated_art.unit("src/main.fab").expect("main").artifact,
        fixture.units[0]
    );
    assert_eq!(
        validated_art
            .unit("src/helper.fab")
            .expect("helper")
            .artifact,
        fixture.units[1]
    );
    assert_eq!(
        validated_art
            .unit("src/main.fab")
            .expect("main")
            .loaded
            .artifact
            .source_identity,
        fixture.units[0].source_identity
    );

    // 2. Wire `+++ sexp hir` documents with candidate modules reordered (`[helper, main]`),
    //    matched by stable identity rather than array position.
    let mut reordered_pkg = fixture.package.clone();
    reordered_pkg.modules.reverse();
    let doc_helper = frame_sexp(&fixture.units[1]);
    let doc_main = frame_sexp(&fixture.units[0]);

    let validated_sexp = validate_pass_package_documents(
        &fixture.package,
        &fixture.units,
        reordered_pkg.clone(),
        vec![&doc_helper, &doc_main],
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect("reordered two-module sexp pass validates");
    assert_eq!(validated_sexp.delta, PackagePassDelta::Identity);
    assert_eq!(validated_sexp.package.modules[0].source, "src/main.fab");
    assert_eq!(validated_sexp.package.modules[1].source, "src/helper.fab");

    // 3. Loader callback path matching `module.document` to document content.
    let doc_map: BTreeMap<&str, &str> = [
        ("module-0.fab", doc_main.as_str()),
        ("module-1.fab", doc_helper.as_str()),
    ]
    .into_iter()
    .collect();
    let validated_loader = validate_pass_package_with_loader(
        &fixture.package,
        &fixture.units,
        reordered_pkg,
        |doc_name| {
            doc_map
                .get(doc_name)
                .map(|s| (*s).to_owned())
                .ok_or_else(|| format!("missing {doc_name}"))
        },
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect("loader pass validates");
    assert_eq!(validated_loader.delta, PackagePassDelta::Identity);

    // Input package remains completely untouched.
    assert_eq!(fixture.package, prev_pkg_snapshot);
    assert_eq!(fixture.units, prev_units_snapshot);
}

#[test]
fn pass_package_four_module_diamond_and_helper_literal_edit_recomputes_digests() {
    let fixture = four_module_diamond_fixture();
    let prev_pkg_snapshot = fixture.package.clone();
    let prev_units_snapshot = fixture.units.clone();
    let stage = stage_ctx();

    // 1. Identity diamond pass (same-spelling `compute` across base/left/right, colliding local DefIds).
    let identity = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect("four-module diamond identity validates");
    assert_eq!(identity.delta, PackagePassDelta::Identity);
    assert_eq!(identity.loaded_units().count(), 4);

    // 2. Permitted body change: edit scalar integer return literal in non-entry `src/base.fab` (5 -> 42)
    //    and `src/left.fab` (11 -> 99), leaving `src/entry.fab` and `src/right.fab` untouched.
    let mut cand_units = fixture.units.clone();
    set_first_return_literal(&mut cand_units[3], 42); // base
    set_first_return_literal(&mut cand_units[1], 99); // left

    let docs: Vec<String> = cand_units.iter().map(frame_sexp).collect();
    let doc_refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let transformed = validate_pass_package_documents(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        doc_refs,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect("permitted non-entry helper literal edits validate");

    assert_eq!(
        transformed.delta,
        PackagePassDelta::Transformed {
            edited_modules: vec!["src/left.fab".to_owned(), "src/base.fab".to_owned()],
        }
    );

    // Unchanged modules keep exact previous content_hash and module_digest.
    let out_entry = transformed.unit("src/entry.fab").expect("entry");
    assert_eq!(out_entry.delta, AdmittedPassDelta::Identity);
    assert_eq!(
        out_entry.artifact.source_identity,
        fixture.units[0].source_identity
    );
    assert_eq!(
        transformed.package.modules[0].module_digest,
        fixture.package.modules[0].module_digest
    );

    let out_right = transformed.unit("src/right.fab").expect("right");
    assert_eq!(out_right.delta, AdmittedPassDelta::Identity);
    assert_eq!(
        out_right.artifact.source_identity,
        fixture.units[2].source_identity
    );
    assert_eq!(
        transformed.package.modules[2].module_digest,
        fixture.package.modules[2].module_digest
    );

    // Edited non-entry helper modules receive fresh host-recomputed content_hash and module_digest
    // and full LoadedUnit reconstruction.
    let out_left = transformed.unit("src/left.fab").expect("left");
    assert!(matches!(
        out_left.delta,
        AdmittedPassDelta::ScalarIntReturnLiteralEdits(_)
    ));
    assert_ne!(
        out_left.artifact.source_identity.content_hash,
        fixture.units[1].source_identity.content_hash
    );
    assert_eq!(
        out_left.loaded.artifact.source_identity,
        out_left.artifact.source_identity
    );
    assert_ne!(
        transformed.package.modules[1].module_digest,
        fixture.package.modules[1].module_digest
    );

    let out_base = transformed.unit("src/base.fab").expect("base");
    assert!(matches!(
        out_base.delta,
        AdmittedPassDelta::ScalarIntReturnLiteralEdits(_)
    ));
    assert_ne!(
        out_base.artifact.source_identity.content_hash,
        fixture.units[3].source_identity.content_hash
    );
    assert_eq!(
        out_base.loaded.artifact.source_identity,
        out_base.artifact.source_identity
    );
    assert_ne!(
        transformed.package.modules[3].module_digest,
        fixture.package.modules[3].module_digest
    );

    // Input package remains untouched.
    assert_eq!(fixture.package, prev_pkg_snapshot);
    assert_eq!(fixture.units, prev_units_snapshot);
}

#[test]
fn pass_package_rejects_missing_unit_and_incomplete_output() {
    let fixture = two_module_fixture();
    let stage = stage_ctx();

    // 1. Candidate package drops `src/helper.fab`.
    let mut missing_pkg = fixture.package.clone();
    missing_pkg.modules[0].imports.clear();
    missing_pkg.modules.pop();
    let err = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        missing_pkg,
        vec![fixture.units[0].clone()],
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("missing unit must fail");
    assert_error_names_module(&err, PassPackageErrorKind::MissingUnit, "src/helper.fab");

    // 2. Candidate package declares 2 modules but supplies only 1 unit.
    let err_count = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        vec![fixture.units[0].clone()],
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("incomplete unit count must fail");
    assert_error_names_module(
        &err_count,
        PassPackageErrorKind::IncompleteOutput,
        "src/helper.fab",
    );

    // 3. Candidate document missing `+++ sexp hir` framing for `src/helper.fab`.
    let doc_main = frame_sexp(&fixture.units[0]);
    let err_doc = validate_pass_package_documents(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        vec![&doc_main, "+++ toml\npass = \"broken\"\n"],
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("incomplete framed document must fail");
    assert_error_names_module(
        &err_doc,
        PassPackageErrorKind::IncompleteOutput,
        "src/helper.fab",
    );

    // 4. Loader fails to read `src/helper.fab` document.
    let err_loader = validate_pass_package_with_loader(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        |doc| {
            if doc == "module-0.fab" {
                Ok(doc_main.clone())
            } else {
                Err("ENOENT".to_owned())
            }
        },
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("missing loader document must fail");
    assert_error_names_module(
        &err_loader,
        PassPackageErrorKind::IncompleteOutput,
        "src/helper.fab",
    );
}

#[test]
fn pass_package_rejects_added_unit_and_duplicate_identity() {
    let fixture = two_module_fixture();
    let stage = stage_ctx();

    // 1. Added unit `src/extra.fab`.
    let mut added_pkg = fixture.package.clone();
    added_pkg.modules.push(EmitterModule {
        source: "src/extra.fab".to_owned(),
        segments: vec!["extra".to_owned()],
        document: "module-2.fab".to_owned(),
        imports: Vec::new(),
        providers: Vec::new(),
        module_digest: Some(sha_fill('9')),
        kind: "module".to_owned(),
        owner: None,
        unit_id: None,
    });
    let extra_unit = i32_func_artifact(
        "src/extra.fab",
        &sha_fill('9'),
        "extra",
        1,
        DefId(USER_DEF_ID_BASE + 1),
    );
    let err_added = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        added_pkg,
        vec![
            fixture.units[0].clone(),
            fixture.units[1].clone(),
            extra_unit,
        ],
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("added unit must fail");
    assert_error_names_module(&err_added, PassPackageErrorKind::AddedUnit, "src/extra.fab");

    // 2. Duplicate module identity (`src/helper.fab` duplicated).
    let mut dup_pkg = fixture.package.clone();
    dup_pkg.modules.push(EmitterModule {
        source: "src/helper.fab".to_owned(),
        segments: vec!["helper_dup".to_owned()],
        document: "module-2.fab".to_owned(),
        imports: Vec::new(),
        providers: Vec::new(),
        module_digest: Some(sha_fill('b')),
        kind: "module".to_owned(),
        owner: None,
        unit_id: None,
    });
    let err_dup = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        dup_pkg,
        vec![
            fixture.units[0].clone(),
            fixture.units[1].clone(),
            fixture.units[1].clone(),
        ],
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("duplicate unit must fail");
    assert_error_names_module(
        &err_dup,
        PassPackageErrorKind::DuplicateUnit,
        "src/helper.fab",
    );
}

#[test]
fn pass_package_rejects_redirected_and_wrong_kind_external_references() {
    let fixture = four_module_diamond_fixture();
    let stage = stage_ctx();

    // 1. Redirected external reference: `src/left.fab` tries to claim an external DefId owned by
    //    `src/right.fab`, which `left` does not import!
    let mut redirected_defs = fixture.external_defs.clone();
    let left_map = redirected_defs.get_mut("src/left.fab").expect("left map");
    left_map
        .insert(
            DefId(USER_DEF_ID_BASE + 799),
            ExternalDefExpectation {
                kind: ExternalDefKind::Function,
                provider: "src/right.fab".to_owned(),
                target: "fn:compute".to_owned(),
            },
        )
        .expect("insert");
    let err_redirect = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&redirected_defs),
        Some(&stage),
    )
    .expect_err("redirected external provider must fail");
    assert_error_names_module(
        &err_redirect,
        PassPackageErrorKind::ExternalReferenceViolation,
        "src/left.fab",
    );

    // 2. Wrong-kind external reference: `src/left.fab` uses `ext_base_struct` (`Type::Struct`)
    //    but external_defs says it is an `Enum`.
    let mut wrong_kind_defs = fixture.external_defs.clone();
    let mut bad_left_map = ExternalDefinitionMap::new();
    bad_left_map
        .insert(
            DefId(USER_DEF_ID_BASE + 700),
            ExternalDefExpectation {
                kind: ExternalDefKind::Enum,
                provider: "base".to_owned(),
                target: "enum:BasePayload".to_owned(),
            },
        )
        .expect("insert");
    wrong_kind_defs.insert("src/left.fab".to_owned(), bad_left_map);
    let err_wrong_kind = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&wrong_kind_defs),
        Some(&stage),
    )
    .expect_err("wrong-kind external reference must fail");
    assert_error_names_module(
        &err_wrong_kind,
        PassPackageErrorKind::ExternalReferenceViolation,
        "src/left.fab",
    );
}

#[test]
fn pass_package_rejects_forged_external_definition_and_missing_cross_module_ref() {
    let fixture = two_module_fixture();
    let stage = stage_ctx();

    // 1. Missing cross-module external ref: omit `src/main.fab`'s ExternalDefinitionMap.
    let empty_defs = BTreeMap::new();
    let err_missing_ext = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&empty_defs),
        Some(&stage),
    )
    .expect_err("missing external definition must fail");
    assert_error_names_module(
        &err_missing_ext,
        PassPackageErrorKind::ExternalReferenceViolation,
        "src/main.fab",
    );

    // 2. Forged external definition: `src/main.fab` claims `src/helper.fab` exports `struct:Phantom`.
    let mut forged_defs = fixture.external_defs.clone();
    forged_defs
        .get_mut("src/main.fab")
        .expect("main map")
        .insert(
            DefId(USER_DEF_ID_BASE + 555),
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "src/helper.fab".to_owned(),
                target: "struct:Phantom".to_owned(),
            },
        )
        .expect("insert");
    let err_forged = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&forged_defs),
        Some(&stage),
    )
    .expect_err("forged external definition must fail");
    assert_error_names_module(
        &err_forged,
        PassPackageErrorKind::ExternalReferenceViolation,
        "src/main.fab",
    );

    // 3. Self-external collision: `src/helper.fab` tries to put its own local DefId in external_defs.
    let mut self_ext = fixture.external_defs.clone();
    let mut helper_map = ExternalDefinitionMap::new();
    helper_map
        .insert(
            DefId(USER_DEF_ID_BASE + 1),
            ExternalDefExpectation {
                kind: ExternalDefKind::Function,
                provider: "src/helper.fab".to_owned(),
                target: "fn:compute".to_owned(),
            },
        )
        .expect("insert");
    self_ext.insert("src/helper.fab".to_owned(), helper_map);
    let err_self = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&self_ext),
        Some(&stage),
    )
    .expect_err("self-external definition must fail");
    assert_error_names_module(
        &err_self,
        PassPackageErrorKind::ExternalReferenceViolation,
        "src/helper.fab",
    );

    // 4. Candidate injects an unrecorded external call DefId into `src/main.fab` body.
    let mut cand_units = fixture.units.clone();
    let HirItemKind::Function(main_fn) = &mut cand_units[0].hir.items[0].kind else {
        panic!("main fn");
    };
    let body = main_fn.body.as_mut().expect("body");
    body.statements[0].kind = HirStatementKind::Expr(HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(12),
                kind: HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 999)),
                ty: None,
                span: Span::new(31, 40),
            }),
            Vec::new(),
            Vec::new(),
            Some(DefId(USER_DEF_ID_BASE + 999)),
        ),
        ty: None,
        span: Span::new(31, 43),
    });
    let err_injected = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        cand_units,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("unrecorded external call must fail");
    assert_error_names_module(
        &err_injected,
        PassPackageErrorKind::ExternalReferenceViolation,
        "src/main.fab",
    );
}

#[test]
fn pass_package_rejects_stale_digests_and_stale_dependent_metadata() {
    let fixture = two_module_fixture();
    let stage = stage_ctx();

    // 1. Forged `source_identity.content_hash` on unchanged `src/helper.fab`.
    let mut bad_hash_units = fixture.units.clone();
    bad_hash_units[1].source_identity.content_hash = sha_fill('f');
    let err_hash = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        bad_hash_units,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("forged content_hash on unchanged unit must fail");
    assert_error_names_module(
        &err_hash,
        PassPackageErrorKind::DigestViolation,
        "src/helper.fab",
    );

    // 2. Stale/forged `module_digest` on unchanged `src/main.fab`.
    let mut bad_mod_digest_pkg = fixture.package.clone();
    bad_mod_digest_pkg.modules[0].module_digest = Some(sha_fill('e'));
    let err_mod_digest = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        bad_mod_digest_pkg,
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("forged module_digest on unchanged unit must fail");
    assert_error_names_module(
        &err_mod_digest,
        PassPackageErrorKind::DigestViolation,
        "src/main.fab",
    );

    // 3. Dropped `module_digest` on `src/helper.fab`.
    let mut dropped_digest_pkg = fixture.package.clone();
    dropped_digest_pkg.modules[1].module_digest = None;
    let err_dropped = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        dropped_digest_pkg,
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("missing module_digest must fail");
    assert_error_names_module(
        &err_dropped,
        PassPackageErrorKind::DigestViolation,
        "src/helper.fab",
    );

    // 4. Stale/mutated `analysis_stamp` and `resolver` on `src/main.fab`.
    let mut stale_stamp_units = fixture.units.clone();
    stale_stamp_units[0].analysis_stamp += 1;
    let err_stamp = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        stale_stamp_units,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mutated analysis_stamp must fail");
    assert_error_names_module(
        &err_stamp,
        PassPackageErrorKind::StaleDependentMetadata,
        "src/main.fab",
    );

    let mut mutated_resolver_units = fixture.units.clone();
    mutated_resolver_units[0].resolver.file_interfaces.clear();
    let err_resolver = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        mutated_resolver_units,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mutated resolver must fail");
    assert_error_names_module(
        &err_resolver,
        PassPackageErrorKind::StaleDependentMetadata,
        "src/main.fab",
    );

    // 5. Mutated `provider_units` on `src/helper.fab`.
    let mut mutated_provider_units = fixture.units.clone();
    let base = text_stub_artifact();
    mutated_provider_units[1].provider_units.insert(
        "norma:io".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(ProviderUnitWire {
            hir: base.hir,
            types: base.types,
            authored_wide_int: base.authored_wide_int,
            resolved_generic_calls: base.resolved_generic_calls,
            conversion_policy_verdicts: base.conversion_policy_verdicts,
            interner: base.interner,
            resolver: base.resolver,
            conversation_constructor: base.conversation_constructor,
            tensor_edge_policies: base.tensor_edge_policies,
            shape_obligations: base.shape_obligations,
            radix_lanes: base.radix_lanes,
            kernel_eligibility: base.kernel_eligibility,
            nested: BTreeMap::new(),
            local_constant_facts: Vec::new(),
        })),
    );
    let err_prov = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        mutated_provider_units,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mutated provider_units must fail");
    assert_error_names_module(
        &err_prov,
        PassPackageErrorKind::StaleDependentMetadata,
        "src/helper.fab",
    );

    // 6. Scalar literal edit invalidated by dependent `function_facts` on `src/helper.fab`.
    let mut dep_fixture = two_module_fixture();
    let helper_fn_def = dep_fixture.units[1].hir.items[0].def_id;
    dep_fixture.units[1].function_facts = FunctionFactTableWire {
        entries: vec![(
            helper_fn_def,
            FunctionFactWire {
                has_direct_failure: true,
                may_fail: true,
                is_async: false,
                is_generator: false,
                requires_await: false,
                call_edges: Vec::new(),
                captures: Vec::new(),
                param_modes: Vec::new(),
                err_ty: None,
            },
        )],
        entry: None,
    };
    let mut dep_cand = dep_fixture.units.clone();
    set_first_return_literal(&mut dep_cand[1], 77);
    let err_dep = validate_pass_package_artifacts(
        &dep_fixture.package,
        &dep_fixture.units,
        dep_fixture.package.clone(),
        dep_cand,
        Some(&dep_fixture.external_defs),
        Some(&stage),
    )
    .expect_err("literal edit with dependent facts must fail");
    assert_error_names_module(
        &err_dep,
        PassPackageErrorKind::StaleDependentMetadata,
        "src/helper.fab",
    );

    // 7. Forged `module_digest` when input package had `None` on `src/helper.fab`.
    let mut no_digest_pkg = fixture.package.clone();
    no_digest_pkg.modules[1].module_digest = None;
    let mut forged_digest_pkg = no_digest_pkg.clone();
    forged_digest_pkg.modules[1].module_digest = Some(sha_fill('c'));
    let err_forged_none = validate_pass_package_artifacts(
        &no_digest_pkg,
        &fixture.units,
        forged_digest_pkg,
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("forged module_digest where none existed must fail");
    assert_error_names_module(
        &err_forged_none,
        PassPackageErrorKind::DigestViolation,
        "src/helper.fab",
    );
}

#[test]
fn pass_package_rejects_changed_public_interface_and_export_signature() {
    let fixture = two_module_fixture();
    let stage = stage_ctx();

    // 1. Candidate alters `src/helper.fab` function qualifier (`is_pure = true`).
    let mut sig_changed = fixture.units.clone();
    let HirItemKind::Function(helper_fn) = &mut sig_changed[1].hir.items[0].kind else {
        panic!("helper fn");
    };
    helper_fn.is_pure = true;
    let err_sig = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        sig_changed,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("changed function signature must fail");
    assert_error_names_module(
        &err_sig,
        PassPackageErrorKind::PublicInterfaceViolation,
        "src/helper.fab",
    );

    // 2. Candidate alters `src/helper.fab` function parameter list (adding param using existing i32 TypeId).
    let mut param_changed = fixture.units.clone();
    let existing_ty = match &param_changed[1].hir.items[0].kind {
        HirItemKind::Function(func) => func.ret_ty.expect("ret_ty"),
        _ => panic!("expected helper function"),
    };
    let param_sym = intern(&mut param_changed[1], "compute");
    if let HirItemKind::Function(helper_fn) = &mut param_changed[1].hir.items[0].kind {
        helper_fn.params.push(HirParam {
            def_id: DefId(USER_DEF_ID_BASE + 99),
            name: param_sym,
            ty: existing_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::new(15, 20),
        });
    }
    let err_param = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        param_changed,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("added parameter to exported function must fail");
    assert_error_names_module(
        &err_param,
        PassPackageErrorKind::PublicInterfaceViolation,
        "src/helper.fab",
    );

    // 3. Cross-module FileExportSnapshot signature mismatch in `src/main.fab`:
    //    `main` claims `helper.compute` takes 1 parameter while `helper` declares 0 parameters.
    let mut bad_export_fixture = two_module_fixture();
    let i32_ty =
        TypeId(u32::try_from(bad_export_fixture.units[0].types.type_count() - 1).expect("type id"));
    if let FileExportSnapshot::Function(sig) =
        &mut bad_export_fixture.units[0].resolver.file_interfaces[0]
            .1
            .exports[0]
            .1
    {
        sig.params.push(ParamType {
            ty: i32_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        });
    }
    let err_cross_sig = validate_pass_package_artifacts(
        &bad_export_fixture.package,
        &bad_export_fixture.units,
        bad_export_fixture.package.clone(),
        bad_export_fixture.units.clone(),
        Some(&bad_export_fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mismatched cross-module export signature must fail");
    assert_error_names_module(
        &err_cross_sig,
        PassPackageErrorKind::PublicInterfaceViolation,
        "src/main.fab",
    );
}

#[test]
fn pass_package_rejects_mutated_dependency_graph_entry_and_identity() {
    let fixture = two_module_fixture();
    let stage = stage_ctx();

    // 1. Mutated entry selection (`src/main.fab` -> `src/helper.fab`).
    let mut entry_pkg = fixture.package.clone();
    entry_pkg.entry = Some("src/helper.fab".to_owned());
    let err_entry = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        entry_pkg,
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mutated entry selection must fail");
    assert_error_names_module(
        &err_entry,
        PassPackageErrorKind::MutatedEntrySelection,
        "src/helper.fab",
    );

    // 2. Mutated dependency graph (`src/main.fab` drops import of `src/helper.fab`).
    let mut dep_pkg = fixture.package.clone();
    dep_pkg.modules[0].imports.clear();
    let err_dep = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        dep_pkg,
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mutated dependency graph must fail");
    assert_error_names_module(
        &err_dep,
        PassPackageErrorKind::MutatedDependencyGraph,
        "src/main.fab",
    );

    // 3. Mutated provider ownership (`src/main.fab` changes provider visibility).
    let mut prov_pkg = fixture.package.clone();
    prov_pkg.modules[0].providers[0].visibility = "private".to_owned();
    let err_prov = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        prov_pkg,
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mutated provider ownership must fail");
    assert_error_names_module(
        &err_prov,
        PassPackageErrorKind::MutatedProviderOwnership,
        "src/main.fab",
    );

    // 4. Mutated module segments on `src/helper.fab`.
    let mut seg_pkg = fixture.package.clone();
    seg_pkg.modules[1].segments = vec!["hijacked".to_owned()];
    let err_seg = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        seg_pkg,
        fixture.units.clone(),
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("mutated module segments must fail");
    assert_error_names_module(
        &err_seg,
        PassPackageErrorKind::MutatedModuleIdentity,
        "src/helper.fab",
    );

    // 5. Forged `source_identity.relative_path` on `src/helper.fab` leaves input untouched.
    let prev_snapshot = fixture.units.clone();
    let mut forged_path_units = fixture.units.clone();
    forged_path_units[1].source_identity.relative_path = "src/forged.fab".to_owned();
    let err_path = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        forged_path_units,
        Some(&fixture.external_defs),
        Some(&stage),
    )
    .expect_err("forged relative_path must fail");
    assert_error_names_module(
        &err_path,
        PassPackageErrorKind::UnitValidationFailed,
        "src/helper.fab",
    );
    assert_eq!(err_path.stage.as_ref(), Some(&stage));
    assert!(err_path.to_string().contains("pkg-const-fold"));
    assert_eq!(fixture.units, prev_snapshot);
}

#[test]
fn pass_package_preserves_test_section_unit_id_and_rejects_atomic_partial_failure() {
    let mut base = two_module_fixture();
    let test_unit = i32_func_artifact(
        "src/helper.__test__.fab",
        &sha_fill('7'),
        "test_compute",
        1,
        DefId(USER_DEF_ID_BASE + 1),
    );
    base.package.modules.push(EmitterModule {
        source: "src/helper.__test__.fab".to_owned(),
        segments: vec!["helper".to_owned(), "__test__".to_owned()],
        document: "module-2.fab".to_owned(),
        imports: vec![EmitterImport {
            binding: "helper".to_owned(),
            source: "src/helper.fab".to_owned(),
        }],
        providers: Vec::new(),
        module_digest: Some(sha_fill('d')),
        kind: "test_section".to_owned(),
        owner: Some("src/helper.fab".to_owned()),
        unit_id: Some("tests/section/helper".to_owned()),
    });
    base.units.push(test_unit);

    // Valid identity pass preserves `test_section` keyed by `tests/section/helper`.
    let validated = validate_pass_package_artifacts(
        &base.package,
        &base.units,
        base.package.clone(),
        base.units.clone(),
        Some(&base.external_defs),
        None,
    )
    .expect("package with test_section validates");
    assert_eq!(
        validated
            .unit("tests/section/helper")
            .expect("test_section")
            .source,
        "src/helper.__test__.fab"
    );

    // Mutate `test_section` owner -> rejected naming `tests/section/helper`.
    let mut bad_owner_pkg = base.package.clone();
    bad_owner_pkg.modules[2].owner = Some("src/main.fab".to_owned());
    let err_owner = validate_pass_package_artifacts(
        &base.package,
        &base.units,
        bad_owner_pkg,
        base.units.clone(),
        Some(&base.external_defs),
        None,
    )
    .expect_err("mutated test_section owner must fail");
    assert_error_names_module(
        &err_owner,
        PassPackageErrorKind::MutatedModuleIdentity,
        "tests/section/helper",
    );

    // Atomic all-or-nothing: valid edit in unit 1 (`src/helper.fab`), invalid i8 overflow in unit 2
    // (`tests/section/helper`) -> entire generation fails naming `tests/section/helper`.
    let mut i8_prev = base.clone();
    let (types, i8_ty) = push_type(
        &i8_prev.units[2].types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
    );
    i8_prev.units[2].types = types;
    if let HirItemKind::Function(func) = &mut i8_prev.units[2].hir.items[0].kind {
        func.ret_ty = Some(i8_ty);
        if let Some(body) = &mut func.body
            && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
        {
            expr.ty = Some(i8_ty);
        }
    }
    let prev_snapshot = i8_prev.units.clone();

    let mut cand_units = i8_prev.units.clone();
    set_first_return_literal(&mut cand_units[1], 55); // valid edit in helper
    set_first_return_literal(&mut cand_units[2], 200); // out-of-range i8 in test_section
    let err_atomic = validate_pass_package_artifacts(
        &i8_prev.package,
        &i8_prev.units,
        i8_prev.package.clone(),
        cand_units,
        Some(&i8_prev.external_defs),
        None,
    )
    .expect_err("out-of-range edit in test_section must reject entire generation");
    assert_error_names_module(
        &err_atomic,
        PassPackageErrorKind::UnitValidationFailed,
        "tests/section/helper",
    );
    assert_eq!(i8_prev.units, prev_snapshot);
}
