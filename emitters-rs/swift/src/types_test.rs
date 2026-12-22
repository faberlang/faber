use super::*;
use radix_types::{IndexId, TypeTable};

// ── Fixture helper for compound-type tests ──────────────────────────

/// Build a codegen over an empty module carrying `types` (ARCH-U5
/// construction contract). The hir and interner are leaked test fixtures;
/// every `type_to_swift` test reads the same table the codegen carries.
fn fixture_codegen(table: &TypeTable) -> crate::SwiftCodegen<'_> {
    use radix_hir::HirModule;
    use radix_lexer::Interner;

    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    crate::SwiftCodegen::new(
        // Leak a box to get a static reference. This is safe in tests
        // because the program lives for the test duration.
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    )
}

/// Shared setup for compound-type `type_to_swift` tests: a fresh table with
/// the fixture's number and rank-0 shape pre-interned. The closure interns
/// its subject types first, then builds the codegen over the finished table.
fn with_fixture<F>(f: F)
where
    F: FnOnce(&mut TypeTable, TypeId, IndexId),
{
    let mut table = TypeTable::new();
    let numerus_id = table.primitive(Primitive::Int);
    let shape_id = table.rank0_shape();
    f(&mut table, numerus_id, shape_id);
}

// ── Individual unsupported type tests ───────────────────────────────
//
// Each variant maps to exactly one match arm in `type_to_swift`.
// Individual tests ensure that a single regression hides at most one
// variant rather than all 20+ at once.

#[test]
fn promissum_rejected_as_unsupported() {
    with_fixture(|table, numerus_id, _| {
        let ty = table.intern(Type::Promise(numerus_id));
        let codegen = fixture_codegen(table);
        assert!(type_to_swift(&codegen, ty).is_err());
    });
}

#[test]
fn infer_var_rejected_as_unsupported() {
    with_fixture(|table, _numerus_id, _| {
        use radix_types::InferVar;
        let ty = table.intern(Type::Infer(InferVar(0)));
        let codegen = fixture_codegen(table);
        assert!(type_to_swift(&codegen, ty).is_err());
    });
}

#[test]
fn value_union_uses_a_synthesized_associated_value_carrier() {
    with_fixture(|table, numerus_id, _| {
        let textus_id = table.primitive(Primitive::String);
        let ty = table.intern(Type::Union(vec![textus_id, numerus_id]));
        let codegen = fixture_codegen(table);
        assert_eq!(type_to_swift(&codegen, ty).unwrap(), "__U_textus_numerus");
        assert_eq!(codegen.union_carrier_entries().len(), 1);
        let mut writer = radix_codegen_shared::CodeWriter::new();
        crate::decl::generate_union_carriers(&codegen, &mut writer).unwrap();
        let declarations = writer.finish();
        assert!(
            declarations.contains("enum __U_textus_numerus: CustomStringConvertible, Sendable {")
        );
        assert!(declarations.contains("case textus(String)"));
        assert!(declarations.contains("case numerus(Int)"));
        assert!(declarations.contains("var description: String"));
        assert!(
            declarations
                .contains("case .textus(let _faberUnionPayload0): return _faberUnionPayload0")
        );
    });
}

#[test]
fn optional_union_keeps_its_native_carrier() {
    with_fixture(|table, numerus_id, _| {
        let nihil = table.primitive(Primitive::None);
        let ty = table.intern(Type::Union(vec![numerus_id, nihil]));
        let codegen = fixture_codegen(table);
        assert_eq!(type_to_swift(&codegen, ty).unwrap(), "Int?");
        assert!(codegen.union_carrier_entries().is_empty());
    });
}

#[test]
fn member_values_wrap_in_their_union_case() {
    with_fixture(|table, numerus_id, _| {
        let textus_id = table.primitive(Primitive::String);
        let union_ty = table.intern(Type::Union(vec![numerus_id, textus_id]));
        let codegen = fixture_codegen(table);
        let value = radix_hir::HirExpression {
            id: radix_hir::HirId(0),
            kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(7)),
            ty: Some(numerus_id),
            span: radix_lexer::Span::default(),
        };
        let mut writer = radix_codegen_shared::CodeWriter::new();
        crate::expr::generate_expr_for_dest(&codegen, &value, Some(union_ty), &mut writer).unwrap();
        assert_eq!(writer.finish(), "__U_textus_numerus.numerus(7)");
    });
}

#[test]
fn canonical_union_order_reuses_one_carrier_name() {
    with_fixture(|table, numerus_id, _| {
        let textus_id = table.primitive(Primitive::String);
        let first = table.intern(Type::Union(vec![numerus_id, textus_id]));
        let second = table.intern(Type::Union(vec![textus_id, numerus_id]));
        let codegen = fixture_codegen(table);
        assert_eq!(
            type_to_swift(&codegen, first).unwrap(),
            type_to_swift(&codegen, second).unwrap()
        );
        assert_eq!(codegen.union_carrier_entries().len(), 1);
        let mut writer = radix_codegen_shared::CodeWriter::new();
        crate::decl::generate_union_carriers(&codegen, &mut writer).unwrap();
        assert_eq!(writer.finish().matches("enum __U_").count(), 1);
    });
}

#[test]
fn error_type_rejected_as_unsupported() {
    with_fixture(|table, _numerus_id, _| {
        let ty = table.intern(Type::Error);
        let codegen = fixture_codegen(table);
        assert!(type_to_swift(&codegen, ty).is_err());
    });
}

// ── Access-marked `Ref` types (need 08592524 item 6) ────────────────
//
// The marker is a compile-time fact: Swift copies value types by value and
// genus instances are class references, so `own`/`copy`/`ref` spell the
// inner type. A `mut` value type still needs `inout` + call-site `&`.

#[test]
fn atomic_type_rejected_as_unsupported() {
    with_fixture(|table, numerus_id, _| {
        let ty = table.intern(Type::Atomic(numerus_id));
        let codegen = fixture_codegen(table);
        assert!(type_to_swift(&codegen, ty).is_err());
    });
}

#[test]
fn async_cursor_type_remains_unsupported() {
    with_fixture(|table, numerus_id, _| {
        let nihil = table.primitive(Primitive::None);
        let ty = table.intern(Type::AsyncCursor(numerus_id, nihil));
        let codegen = fixture_codegen(table);
        assert!(type_to_swift(&codegen, ty).is_err());
    });
}

#[test]
fn sized_numeric_width_family_mismatch_rejected() {
    with_fixture(|table, _numerus_id, _| {
        use radix_types::NumericWidth;
        let mismatches = [
            (Primitive::Int, NumericWidth::F32),
            (Primitive::Float, NumericWidth::U8),
        ];
        let mut tys = Vec::new();
        for (prim, width) in &mismatches {
            tys.push((
                table.intern(Type::SizedNumeric(*prim, *width)),
                (*prim, *width),
            ));
        }
        let codegen = fixture_codegen(table);
        for (ty, (prim, width)) in tys {
            assert!(
                type_to_swift(&codegen, ty).is_err(),
                "expected {prim:?}/{width:?} family mismatch to be rejected"
            );
        }
    });
}

/// An unsupported modular-word width (e.g. a float width) still fails
/// closed — the reject is the oracle for family mismatches.
#[test]
fn modular_word_bad_width_rejected_as_unsupported() {
    with_fixture(|table, _numerus_id, _| {
        use radix_types::NumericWidth;
        let ty = table.intern(Type::ModularWord(NumericWidth::F32));
        let codegen = fixture_codegen(table);
        assert!(type_to_swift(&codegen, ty).is_err());
    });
}

// ── Set type (supported) ───────────────────────────────────────────────

// ── error_type_can_conform_to_error coverage ───────────────────────────

#[test]
fn error_type_primitive_does_not_conform() {
    let types = TypeTable::new();
    let prim_ty = types.primitive(Primitive::Int);
    let codegen = fixture_codegen(&types);
    assert!(!error_type_can_conform_to_error(prim_ty, &codegen));
}

#[test]
fn error_type_array_does_not_conform() {
    let mut types = TypeTable::new();
    let arr_ty = types.intern(Type::Array(types.primitive(Primitive::Int)));
    let codegen = fixture_codegen(&types);
    assert!(!error_type_can_conform_to_error(arr_ty, &codegen));
}

#[test]
fn error_type_option_does_not_conform() {
    let mut types = TypeTable::new();
    let opt_ty = types.intern(Type::Option(types.primitive(Primitive::Int)));
    let codegen = fixture_codegen(&types);
    assert!(!error_type_can_conform_to_error(opt_ty, &codegen));
}

// bf16-U3: Swift mirrors its f16 posture where a carrier exists — f16 is
// native `Float16`; bf16 has no Swift carrier and fails closed (never a
// silent `Float` widening).
#[test]
fn fractus_bf16_fails_closed_where_no_carrier() {
    use radix_types::NumericWidth;
    with_fixture(|table, _numerus_id, _| {
        let ty = table.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::BF16));
        let codegen = fixture_codegen(table);
        let err = type_to_swift(&codegen, ty).expect_err("bf16 has no Swift carrier");
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "kind" && arg.value == "BF16 on fractus"),
            "structured BF16 on fractus kind, got: {err:?}"
        );
    });
}

#[test]
fn numerus_inf_uses_magnus_while_fractus_inf_is_refused() {
    use radix_types::NumericWidth;
    assert_eq!(
        sized_numeric_to_swift(Primitive::Int, NumericWidth::Inf)
            .expect("Magnus is the Swift inf carrier"),
        "Magnus"
    );
    let err = sized_numeric_to_swift(Primitive::Float, NumericWidth::Inf)
        .expect_err("inf remains invalid for fractus");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "kind" && arg.value == "Inf on fractus"),
        "structured fractus inf refusal, got: {err:?}"
    );
}

// ── Declaration-parameter spelling (`@escaping`) ────────────────────
//
// A Swift closure parameter is non-escaping by default, so a parameter
// typed as a bare function must carry `@escaping`. Optional closures and
// closures nested in other compound types are implicitly escaping and
// must stay unmarked.

#[test]
fn param_option_func_has_no_escaping() {
    with_fixture(|table, numerus_id, _| {
        use radix_types::{FuncSig, ParamType, SemanticParamMode};
        let func_sig = FuncSig {
            type_params: vec![],
            params: vec![ParamType {
                ty: numerus_id,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: numerus_id,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        let func = table.intern(Type::Func(func_sig));
        let option = table.intern(Type::Option(func));
        let codegen = fixture_codegen(table);
        assert_eq!(
            param_type_to_swift_mode(&codegen, option, false).unwrap(),
            "((Int) -> Int)?"
        );
    });
}

#[test]
fn param_plain_type_unchanged() {
    with_fixture(|table, numerus_id, _| {
        let codegen = fixture_codegen(table);
        assert_eq!(
            param_type_to_swift_mode(&codegen, numerus_id, false).unwrap(),
            "Int"
        );
    });
}

#[test]
fn param_mutable_interface_peels_ref_without_faber_ref_or_inout() {
    let mut table = TypeTable::new();
    let iface = table.intern(Type::Interface(radix_types::DefId(42)));
    let mut_ref = table.intern(Type::Ref(radix_types::SemanticMutability::Mutable, iface));
    let mut interner = radix_lexer::Interner::new();
    let iface_name = interner.intern("Grower");
    let hir = radix_hir::HirModule {
        items: vec![radix_hir::HirItem {
            annotations: vec![],
            id: radix_hir::HirId(1),
            def_id: radix_types::DefId(42),
            kind: radix_hir::HirItemKind::Interface(radix_hir::HirInterface {
                sizes: Vec::new(),
                name: iface_name,
                type_params: vec![],
                methods: vec![],
            }),
            span: radix_lexer::Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(&hir, &table, &interner);
    assert_eq!(
        param_type_to_swift_mode(&codegen, mut_ref, true).unwrap(),
        "Grower"
    );
}

// ── Alias applications ──────────────────────────────────────────────

/// Build a codegen over a module whose single item is `typus Listam<T> = [T]`
/// (`generic`) or `typus Listam = [T]` (not generic), both on `DefId(1)`.
/// Returns the codegen plus the use-site application `Type::Alias(Listam, [Int])`.
fn alias_fixture(generic: bool) -> (crate::SwiftCodegen<'static>, TypeId) {
    use radix_hir::{
        HirItem, HirItemKind, HirModule, HirTypeAlias, HirTypeParam, HirTypeParamConstraint,
    };
    use radix_lexer::{Interner, Span};
    use radix_syntax::GenericParamKind;
    use radix_types::DefId;

    let table: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let int_id = table.primitive(Primitive::Int);
    let list_int = table.array(int_id);
    let applied = table.intern(Type::Alias(DefId(1), list_int));
    let mut interner = Interner::new();
    let alias_name = interner.intern("Listam");
    let param_name = interner.intern("T");
    let hir = HirModule {
        items: vec![HirItem {
            annotations: vec![],
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::TypeAlias(HirTypeAlias {
                name: alias_name,
                type_params: if generic {
                    vec![HirTypeParam {
                        domain: None,
                        def_id: DefId(2),
                        kind: GenericParamKind::Type,
                        name: param_name,
                        span: Span::default(),
                        constraint: HirTypeParamConstraint::Any,
                        default: None,
                    }]
                } else {
                    vec![]
                },
                ty: list_int,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    (codegen, applied)
}

/// A generic alias application renders as its already-substituted body: the
/// alias name itself is never spelled in Swift output.
#[test]
fn generic_alias_application_renders_the_substituted_body() {
    let (codegen, applied) = alias_fixture(true);
    let rendered = type_to_swift(&codegen, applied).expect("a generic alias application renders");
    assert_eq!(rendered, "[Int]");
}

/// A non-generic alias application keeps the alias's own name.
#[test]
fn non_generic_alias_application_keeps_the_alias_name() {
    let (codegen, applied) = alias_fixture(false);
    let rendered = type_to_swift(&codegen, applied).expect("a named alias application renders");
    assert_eq!(rendered, "Listam");
}

/// Compile-time policy arguments erase from applied nominal types in Swift output.
#[test]
fn policy_generic_applied_nominal_erases_policy_args_in_swift() {
    use radix_hir::{
        HirItem, HirItemKind, HirModule, HirStruct, HirTypeParam, HirTypeParamConstraint,
    };
    use radix_lexer::{Interner, Span};
    use radix_syntax::GenericParamKind;
    use radix_types::{AppliedArg, DefId, GenericPolicyArg};

    let table: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let int_id = table.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let box_name = interner.intern("Capsa");
    let pair_name = interner.intern("Pair");
    let t_name = interner.intern("T");
    let v_name = interner.intern("V");
    let sum_name = interner.intern("summa");

    let box_base = table.intern(Type::Struct(DefId(10)));
    let pair_base = table.intern(Type::Struct(DefId(11)));
    let box_applied = table.intern(Type::Applied(
        box_base,
        vec![AppliedArg::Policy(GenericPolicyArg::Policy(sum_name))],
    ));
    let pair_applied = table.intern(Type::Applied(
        pair_base,
        vec![
            AppliedArg::Type(int_id),
            AppliedArg::Policy(GenericPolicyArg::Policy(sum_name)),
        ],
    ));

    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: vec![],
                id: radix_hir::HirId(1),
                def_id: DefId(10),
                kind: HirItemKind::Struct(HirStruct {
                    name: box_name,
                    type_params: vec![HirTypeParam {
                        domain: None,
                        def_id: DefId(12),
                        kind: GenericParamKind::Policy,
                        name: v_name,
                        span: Span::default(),
                        constraint: HirTypeParamConstraint::Any,
                        default: None,
                    }],
                    fields: vec![],
                    methods: vec![],
                    implements: vec![],
                }),
                span: Span::default(),
            },
            HirItem {
                annotations: vec![],
                id: radix_hir::HirId(2),
                def_id: DefId(11),
                kind: HirItemKind::Struct(HirStruct {
                    name: pair_name,
                    type_params: vec![
                        HirTypeParam {
                            domain: None,
                            def_id: DefId(13),
                            kind: GenericParamKind::Type,
                            name: t_name,
                            span: Span::default(),
                            constraint: HirTypeParamConstraint::Any,
                            default: None,
                        },
                        HirTypeParam {
                            domain: None,
                            def_id: DefId(14),
                            kind: GenericParamKind::Policy,
                            name: v_name,
                            span: Span::default(),
                            constraint: HirTypeParamConstraint::Any,
                            default: None,
                        },
                    ],
                    fields: vec![],
                    methods: vec![],
                    implements: vec![],
                }),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    assert_eq!(
        type_to_swift(&codegen, box_applied).expect("policy-only applied struct renders"),
        "Capsa"
    );
    assert_eq!(
        type_to_swift(&codegen, pair_applied).expect("mixed type+policy applied struct renders"),
        "Pair<Int>"
    );
}

#[test]
fn record_type_declaration_and_literal_match_sorted_labels_and_preserve_written_order() {
    use handroll::FxHashMap;
    use radix_hir::{
        HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirObjectField,
        HirObjectKey,
    };
    use radix_lexer::{Interner, Span};

    let mut interner = Interner::new();
    let nomen = interner.intern("nomen");
    let epistula = interner.intern("epistula");
    let munus = interner.intern("munus");
    let gaius = interner.intern("Gaius");
    let email = interner.intern("g@roma.com");
    let admin = interner.intern("admin");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let mut fields = FxHashMap::default();
    fields.insert(nomen, textus);
    fields.insert(epistula, textus);
    fields.insert(munus, textus);
    let record_ty = table.intern(Type::Record(fields));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    codegen.prepare_record_type_names();

    let mut decl_writer = radix_codegen_shared::CodeWriter::new();
    generate_record_type_declarations(&codegen, &mut decl_writer)
        .expect("record declarations emit");
    let decls = decl_writer.finish();
    assert!(
        decls.contains("struct __FaberRecord0: Sendable {"),
        "{decls}"
    );
    assert!(
        decls
            .contains("var __faber_written_order: [String] = [\"epistula\", \"munus\", \"nomen\"]"),
        "{decls}"
    );
    assert!(
        decls.contains("extension __FaberRecord0: CustomStringConvertible"),
        "{decls}"
    );

    let obj_fields = vec![
        HirObjectField {
            key: HirObjectKey::Ident(nomen),
            value: Some(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Literal(HirLiteral::String(gaius)),
                ty: Some(textus),
                span: Span::default(),
            }),
        },
        HirObjectField {
            key: HirObjectKey::Ident(epistula),
            value: Some(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::String(email)),
                ty: Some(textus),
                span: Span::default(),
            }),
        },
        HirObjectField {
            key: HirObjectKey::Ident(munus),
            value: Some(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::String(admin)),
                ty: Some(textus),
                span: Span::default(),
            }),
        },
    ];
    let expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Literal(HirLiteral::Nil),
                ty: Some(record_ty),
                span: Span::default(),
            }),
            target: record_ty,
            entries: Some(obj_fields),
        },
        ty: Some(record_ty),
        span: Span::default(),
    };
    let mut expr_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::generate_expr(&codegen, &expr, &mut expr_writer).expect("record literal emits");
    assert_eq!(
        expr_writer.finish(),
        "({ () -> __FaberRecord0 in let b0_rec_0: String = \"Gaius\"; let b0_rec_1: String = \"g@roma.com\"; let b0_rec_2: String = \"admin\"; return __FaberRecord0(epistula: b0_rec_1, munus: b0_rec_2, nomen: b0_rec_0, __faber_written_order: [\"nomen\", \"epistula\", \"munus\"]) })()"
    );
}

#[test]
fn record_update_preserves_source_display_order_and_escapes_special_labels() {
    use handroll::FxHashMap;
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
        HirModule, HirObjectField, HirObjectKey, HirStatement, HirStatementKind,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::DefId;

    let mut interner = Interner::new();
    let special = interner.intern("a\"b\\c\nd");
    let plain = interner.intern("plain");
    let updated_val = interner.intern("ok");
    let src_name = interner.intern("src");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let mut fields = FxHashMap::default();
    fields.insert(special, textus);
    fields.insert(plain, textus);
    let record_ty = table.intern(Type::Record(fields));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(9),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: DefId(99),
                    name: src_name,
                    ty: Some(record_ty),
                    init: None,
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span: Span::default(),
            }],
            None,
            Span::default(),
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    codegen.prepare_record_type_names();

    let mut decl_writer = radix_codegen_shared::CodeWriter::new();
    generate_record_type_declarations(&codegen, &mut decl_writer)
        .expect("record declarations emit");
    let decls = decl_writer.finish();
    assert!(
        decls.contains("case \"a\\\"b\\\\c\\nd\": parts.append(\"a\\\"b\\\\c\\nd = \\("),
        "{decls}"
    );
    assert!(
        decls.contains("var __faber_written_order: [String] = [\"a\\\"b\\\\c\\nd\", \"plain\"]"),
        "{decls}"
    );

    let update_expr = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(HirLiteral::Nil),
                ty: Some(record_ty),
                span: Span::default(),
            }),
            target: record_ty,
            entries: Some(vec![
                HirObjectField {
                    key: HirObjectKey::Ident(plain),
                    value: Some(HirExpression {
                        id: HirId(12),
                        kind: HirExpressionKind::Literal(HirLiteral::String(updated_val)),
                        ty: Some(textus),
                        span: Span::default(),
                    }),
                },
                HirObjectField {
                    key: HirObjectKey::Spread(HirExpression {
                        id: HirId(13),
                        kind: HirExpressionKind::Path(DefId(99)),
                        ty: Some(record_ty),
                        span: Span::default(),
                    }),
                    value: None,
                },
            ]),
        },
        ty: Some(record_ty),
        span: Span::default(),
    };
    let mut update_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::generate_expr(&codegen, &update_expr, &mut update_writer)
        .expect("record update emits");
    let updated = update_writer.finish();
    assert_eq!(
        updated,
        "{ () -> __FaberRecord0 in let b0_1: String = \"ok\"; let b0 = l_src; return __FaberRecord0(a\"b\\c\nd: b0.a\"b\\c\nd, plain: b0_1, __faber_written_order: b0.__faber_written_order) }()"
    );
}

#[test]
fn record_with_description_field_uses_collision_safe_display_method() {
    use handroll::FxHashMap;
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLocal, HirLocalSize, HirModule,
        HirStatement, HirStatementKind,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::DefId;

    let mut interner = Interner::new();
    let description = interner.intern("description");
    let count = interner.intern("count");
    let rec_name = interner.intern("rec");
    let slot_template = interner.intern("§");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let numerus = table.primitive(Primitive::Int);
    let mut fields = FxHashMap::default();
    fields.insert(description, textus);
    fields.insert(count, numerus);
    let record_ty = table.intern(Type::Record(fields));
    let param_ty = table.intern(Type::Param(rec_name));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let span = Span::default();
    let hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: DefId(80),
                    name: rec_name,
                    ty: Some(record_ty),
                    init: None,
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span,
            }],
            None,
            span,
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    codegen.prepare_record_type_names();

    let mut decl_writer = radix_codegen_shared::CodeWriter::new();
    generate_record_type_declarations(&codegen, &mut decl_writer)
        .expect("record declarations emit");
    let decls = decl_writer.finish();
    assert!(decls.contains("var description: String"), "{decls}");
    assert!(!decls.contains("CustomStringConvertible"), "{decls}");
    assert!(
        decls.contains(
            "protocol __FaberRecordDescribable {\n    func __faber_description() -> String\n}"
        ),
        "{decls}"
    );
    assert!(
        decls.contains(
            "extension __FaberRecord0: __FaberRecordDescribable {\n    func __faber_description() -> String {"
        ),
        "{decls}"
    );

    let record = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(DefId(80)),
        ty: Some(record_ty),
        span,
    };
    let mut print_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::write_scribe_arg_value(&codegen, &record, &mut print_writer, false)
        .expect("record print emits");
    assert_eq!(print_writer.finish(), "(l_rec).__faber_description()");

    let shown_param = crate::show::show_member(&codegen, "x", param_ty, false);
    assert!(
        shown_param.contains(
            "if let d = v as? __FaberRecordDescribable { return d.__faber_description() }"
        ),
        "{shown_param}"
    );

    let conversio = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Conversion {
            source: Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Path(DefId(80)),
                ty: Some(record_ty),
                span,
            }),
            target: radix_hir::HirConversionTarget::Type(textus),
            params: vec![],
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(textus),
        span,
    };
    let mut text_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::generate_expr(&codegen, &conversio, &mut text_writer)
        .expect("record text conversion emits");
    assert_eq!(text_writer.finish(), "(l_rec).__faber_description()");

    let scriptum = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::FormatCall(
            slot_template,
            vec![HirExpression {
                id: HirId(7),
                kind: HirExpressionKind::Path(DefId(80)),
                ty: Some(record_ty),
                span,
            }],
        ),
        ty: Some(textus),
        span,
    };
    let mut interp_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::generate_expr(&codegen, &scriptum, &mut interp_writer)
        .expect("record scriptum emits");
    assert!(
        interp_writer
            .finish()
            .contains("(l_rec).__faber_description()"),
    );
}

#[test]
fn record_with_both_description_and_faber_description_fields_conforms_for_generic_display() {
    use handroll::FxHashMap;
    use radix_hir::HirModule;
    use radix_lexer::Interner;

    let mut interner = Interner::new();
    let description = interner.intern("description");
    let faber_description = interner.intern("__faber_description");
    let param_sym = interner.intern("T");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let mut fields = FxHashMap::default();
    fields.insert(description, textus);
    fields.insert(faber_description, textus);
    table.intern(Type::Record(fields));
    let param_ty = table.intern(Type::Param(param_sym));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    codegen.prepare_record_type_names();

    let mut decl_writer = radix_codegen_shared::CodeWriter::new();
    generate_record_type_declarations(&codegen, &mut decl_writer)
        .expect("record declarations emit");
    let decls = decl_writer.finish();
    assert!(
        decls.contains(
            "protocol __FaberRecordDescribable {\n    func __faber_description_() -> String\n}"
        ),
        "{decls}"
    );
    assert!(
        decls.contains(
            "extension __FaberRecord0: __FaberRecordDescribable {\n    func __faber_description_() -> String {"
        ),
        "{decls}"
    );
    let shown_param = crate::show::show_member(&codegen, "x", param_ty, false);
    assert!(
        shown_param.contains(
            "if let d = v as? __FaberRecordDescribable { return d.__faber_description_() }"
        ),
        "{shown_param}"
    );
}

#[test]
fn out_of_order_record_literal_with_throwing_field_marks_closure_throws() {
    use handroll::FxHashMap;
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
        HirLiteral, HirModule, HirObjectField, HirObjectKey,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::DefId;

    let mut interner = Interner::new();
    let z_field = interner.intern("z");
    let a_field = interner.intern("a");
    let fallible_fn = interner.intern("risky");
    let err_sym = interner.intern("boom");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let numerus = table.primitive(Primitive::Int);
    let mut fields = FxHashMap::default();
    fields.insert(z_field, numerus);
    fields.insert(a_field, numerus);
    let record_ty = table.intern(Type::Record(fields));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let span = Span::default();
    let _ = err_sym;
    let func = HirFunction {
        name: fallible_fn,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(numerus),
        err_ty: Some(textus),
        body: Some(HirBlock::simple(vec![], None, span)),
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(3),
            def_id: DefId(50),
            kind: HirItemKind::Function(Box::new(func)),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    codegen.prepare_record_type_names();

    let obj_fields = vec![
        HirObjectField {
            key: HirObjectKey::Ident(z_field),
            value: Some(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Call(
                    Box::new(HirExpression {
                        id: HirId(5),
                        kind: HirExpressionKind::Path(DefId(50)),
                        ty: None,
                        span,
                    }),
                    vec![],
                    vec![],
                    None,
                ),
                ty: Some(numerus),
                span,
            }),
        },
        HirObjectField {
            key: HirObjectKey::Ident(a_field),
            value: Some(HirExpression {
                id: HirId(6),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(numerus),
                span,
            }),
        },
    ];
    let expr = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Literal(HirLiteral::Nil),
                ty: Some(record_ty),
                span,
            }),
            target: record_ty,
            entries: Some(obj_fields),
        },
        ty: Some(record_ty),
        span,
    };
    let mut expr_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::generate_expr(&codegen, &expr, &mut expr_writer).expect("record literal emits");
    let emitted = expr_writer.finish();
    assert_eq!(
        emitted,
        "try ({ () throws -> __FaberRecord0 in let b0_rec_0: Int = try risky(); let b0_rec_1: Int = 1; return __FaberRecord0(a: b0_rec_1, z: b0_rec_0, __faber_written_order: [\"z\", \"a\"]) })()"
    );
}

#[test]
fn out_of_order_record_literal_with_throwing_template_marks_closure_throws() {
    use handroll::FxHashMap;
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
        HirLiteral, HirModule, HirObjectField, HirObjectKey,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::DefId;

    let mut interner = Interner::new();
    let z_field = interner.intern("z");
    let a_field = interner.intern("a");
    let fallible_fn = interner.intern("risky");
    let template_sym = interner.intern("val=§");
    let ok_sym = interner.intern("ok");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let numerus = table.primitive(Primitive::Int);
    let mut fields = FxHashMap::default();
    fields.insert(z_field, textus);
    fields.insert(a_field, textus);
    let record_ty = table.intern(Type::Record(fields));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let span = Span::default();
    let func = HirFunction {
        name: fallible_fn,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(numerus),
        err_ty: Some(textus),
        body: Some(HirBlock::simple(vec![], None, span)),
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(3),
            def_id: DefId(50),
            kind: HirItemKind::Function(Box::new(func)),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    codegen.prepare_record_type_names();

    let call_expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Path(DefId(50)),
                ty: None,
                span,
            }),
            vec![],
            vec![],
            None,
        ),
        ty: Some(numerus),
        span,
    };
    let obj_fields = vec![
        HirObjectField {
            key: HirObjectKey::Ident(z_field),
            value: Some(HirExpression {
                id: HirId(6),
                kind: HirExpressionKind::FormatCall(template_sym, vec![call_expr]),
                ty: Some(textus),
                span,
            }),
        },
        HirObjectField {
            key: HirObjectKey::Ident(a_field),
            value: Some(HirExpression {
                id: HirId(7),
                kind: HirExpressionKind::Literal(HirLiteral::String(ok_sym)),
                ty: Some(textus),
                span,
            }),
        },
    ];
    let expr = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(9),
                kind: HirExpressionKind::Literal(HirLiteral::Nil),
                ty: Some(record_ty),
                span,
            }),
            target: record_ty,
            entries: Some(obj_fields),
        },
        ty: Some(record_ty),
        span,
    };
    let mut expr_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::generate_expr(&codegen, &expr, &mut expr_writer).expect("record literal emits");
    assert_eq!(
        expr_writer.finish(),
        "try ({ () throws -> __FaberRecord0 in let b0_rec_0: String = \"val=\\(try risky())\"; let b0_rec_1: String = \"ok\"; return __FaberRecord0(a: b0_rec_1, z: b0_rec_0, __faber_written_order: [\"z\", \"a\"]) })()"
    );
}

#[test]
fn out_of_order_record_literal_with_throwing_closure_field_stays_nonthrowing() {
    use handroll::FxHashMap;
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
        HirLiteral, HirModule, HirObjectField, HirObjectKey,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{DefId, FuncSig};

    let mut interner = Interner::new();
    let z_field = interner.intern("z");
    let a_field = interner.intern("a");
    let fallible_fn = interner.intern("risky");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let numerus = table.primitive(Primitive::Int);
    let fn_ty = table.intern(Type::Func(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: numerus,
        err: Some(textus),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let mut fields = FxHashMap::default();
    fields.insert(z_field, fn_ty);
    fields.insert(a_field, numerus);
    let record_ty = table.intern(Type::Record(fields));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let span = Span::default();
    let func = HirFunction {
        name: fallible_fn,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(numerus),
        err_ty: Some(textus),
        body: Some(HirBlock::simple(vec![], None, span)),
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(3),
            def_id: DefId(50),
            kind: HirItemKind::Function(Box::new(func)),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    );
    codegen.prepare_record_type_names();

    let call_expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Path(DefId(50)),
                ty: None,
                span,
            }),
            vec![],
            vec![],
            None,
        ),
        ty: Some(numerus),
        span,
    };
    let closure_expr = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Closure(vec![], Some(numerus), Some(textus), Box::new(call_expr)),
        ty: Some(fn_ty),
        span,
    };
    let obj_fields = vec![
        HirObjectField {
            key: HirObjectKey::Ident(z_field),
            value: Some(closure_expr),
        },
        HirObjectField {
            key: HirObjectKey::Ident(a_field),
            value: Some(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(numerus),
                span,
            }),
        },
    ];
    let expr = HirExpression {
        id: HirId(9),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(10),
                kind: HirExpressionKind::Literal(HirLiteral::Nil),
                ty: Some(record_ty),
                span,
            }),
            target: record_ty,
            entries: Some(obj_fields),
        },
        ty: Some(record_ty),
        span,
    };
    let mut expr_writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::generate_expr(&codegen, &expr, &mut expr_writer).expect("record literal emits");
    let emitted = expr_writer.finish();
    assert!(
        emitted.starts_with("({ () -> __FaberRecord0 in "),
        "{emitted}"
    );
    assert!(emitted.contains("try risky()"), "{emitted}");
}

#[test]
fn swift_expr_escaping_effects_handles_try_and_await() {
    use crate::expr::collection::swift_expr_escaping_effects;

    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try f();"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try(f());"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = await f();"),
        (false, true)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try await f();"),
        (true, true)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try? await f();"),
        (false, true)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try? f();"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try! f();"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try ? f();"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects(
            "let b0_rec_0 = ((try? try ({ () throws in return 0 })()) ?? 0);"
        ),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = (try? try risky());"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = (try? f()) + try g();"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = f(try? handled(), try throwing());"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = f(try? handled(a, b), try throwing());"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = [try? handled(), try throwing()];"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = (cond ? try? handled() : try throwing());"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = ((try? try risky()) ?? try fallback());"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = \"val=\\(try f())\";"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = \"val=\\(await f())\";"),
        (false, true)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = \"try f() await g()\";"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try? f();"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = try! f();"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = faberTryBang { try await f() };"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = { try await f() };"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let b0_rec_0 = retry() + awaiting();"),
        (false, false)
    );
    // Carried reductions emit the throwing call inside the `for` body. That
    // brace is not a closure, so the wrapper IIFE still has to be `try`/`throws`.
    assert_eq!(
        swift_expr_escaping_effects(
            "var l_acc: Int = 0\nfor l_x in [3, 4, -1, 8] {\nlet l_v = try accept_positive(l_x)\nl_acc = l_acc + l_v\n}\nreturn l_acc\n"
        ),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("for l_x in xs {\nif l_x < 0 {\ntry f()\n}\n}"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("while ready {\nawait tick()\n}"),
        (false, true)
    );
    assert_eq!(
        swift_expr_escaping_effects("while let x = it.next() {\ntry f(x)\n}"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("for x in xs {\ntry? f()\n}"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("for x in xs {\n(try? f()) + try g()\n}"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do { try await f() } catch { }"),
        (false, true)
    );
    assert_eq!(
        swift_expr_escaping_effects("do { try await f() } catch { try g() }"),
        (true, true)
    );
    assert_eq!(
        swift_expr_escaping_effects("do { { try await f() } } catch { }"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do {\ntry f()\n} catch {\n}"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do {\ntry f()\n} catch {\ntry g()\n}"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do {\ntry f()\n}"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("if c {\nlet f = { try g() }\n}"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("for x in xs {\nfoo { try g() }\n}"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("repeat {\ntry f()\n} while c"),
        (true, false)
    );
    // Quoted `)` is not the condition closer, so the carried-reduction body
    // still escapes `try` (and the wrapper is invoked with `try`).
    assert_eq!(
        swift_expr_escaping_effects(
            "var l_acc: Int = 99\ndo {\nif (l_x == \")\") {\nreturn try f(x: -1)\n}\nreturn l_acc\n}\n"
        ),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do { do { try f() } catch { try g() } } catch { }"),
        (false, false)
    );

    let body = "do { try await f() } catch {}";
    let mut writer = radix_codegen_shared::CodeWriter::new();
    crate::expr::control::write_effect_propagating_iife("Void", body, &mut writer);
    let emitted = writer.finish();
    assert_eq!(
        emitted,
        "await ({ () async -> Void in do { try await f() } catch {} })()"
    );
    // Skip only the toolchain typecheck when swiftc is unavailable; the
    // scanner/wrapper assertions above stay unconditional.
    let swiftc_available = std::process::Command::new("swiftc")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());
    if swiftc_available {
        let source =
            format!("func f() async throws {{}}\nfunc test() async {{\n    {emitted}\n}}\n");
        use std::io::Write;
        let mut child = std::process::Command::new("swiftc")
            .args(["-typecheck", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("swiftc");
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(source.as_bytes())
            .expect("write");
        let output = child.wait_with_output().expect("swiftc");
        assert!(
            output.status.success(),
            "swiftc -typecheck failed:\n{}\n{source}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    // A direct fault in a carried reduction body escapes the wrapper.
    assert_eq!(
        swift_expr_escaping_effects(
            "var l_acc: Int = 0\nfor l_x in [3, -1] {\nif l_x < 0 {\nthrow FaberRuntimeError.error(\"negative\")\n}\nl_acc = l_acc + l_x\n}\nreturn l_acc\n"
        ),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects(
            "var l_acc: Int = 99\ndo {\nif (l_x == \"ok\") {\nreturn try f(x: -1)\n}\nreturn l_acc\n}\n"
        ),
        (true, false)
    );
    // Same isolation for delimiters that sit in comments.
    assert_eq!(
        swift_expr_escaping_effects(
            "do {\nif (l_x == 1 /* ) */) {\nreturn try f(x: -1)\n}\nreturn l_acc\n}\n"
        ),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do {\nif (l_x == 1) // )\n{\nreturn try f(x: -1)\n}\n}\n"),
        (true, false)
    );
    // Nested closures stay opaque, including beside a quoted parenthesis.
    assert_eq!(
        swift_expr_escaping_effects("if (l_x == \")\") {\nlet f = { try g() }\n}\n"),
        (false, false)
    );
    // A complete interpolation in the header is not a closure: its `)` and
    // `]` do not close the condition, so the body still escapes `try`.
    assert_eq!(
        swift_expr_escaping_effects("for l_x in [\"\\(l_y)\"] {\ntry f()\n}"),
        (true, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("while (\"\\(l_y)\" == \"ok\") {\ntry f()\n}"),
        (true, false)
    );
    // A brace inside an interpolation is inside a string, so it is still a
    // nested closure for the surrounding statement.
    assert_eq!(
        swift_expr_escaping_effects("if c {\nlet s = \"\\({ try g() })\"\n}"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do { throw Bad.error } catch {}"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("do {\nthrow Bad.error\n} catch {\n}"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("{ throw Bad.error }"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("foo { throw Bad.error }"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let s = \"throw Bad.error\""),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("// throw Bad.error\nreturn 1"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("/* throw Bad.error */ return 1"),
        (false, false)
    );
    assert_eq!(
        swift_expr_escaping_effects("let throwing = 1"),
        (false, false)
    );
}

#[test]
fn out_of_order_record_literal_with_throwing_conversio_marks_closure_throws() {
    use handroll::FxHashMap;
    use radix_hir::{
        HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirId,
        HirItem, HirItemKind, HirLiteral, HirModule, HirObjectField, HirObjectKey,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::DefId;

    let mut interner = Interner::new();
    let z_field = interner.intern("z");
    let a_field = interner.intern("a");
    let caller_sym = interner.intern("caller");

    let mut table = TypeTable::new();
    let textus = table.primitive(Primitive::String);
    let numerus = table.primitive(Primitive::Int);
    let dec64 = table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let mut fields = FxHashMap::default();
    fields.insert(z_field, dec64);
    fields.insert(a_field, numerus);
    let record_ty = table.intern(Type::Record(fields));
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let span = Span::default();
    let conv_expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Conversion {
            source: Box::new(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Literal(HirLiteral::Int(42)),
                ty: Some(numerus),
                span,
            }),
            target: HirConversionTarget::Type(dec64),
            params: vec![],
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(dec64),
        span,
    };
    let obj_fields = vec![
        HirObjectField {
            key: HirObjectKey::Ident(z_field),
            value: Some(conv_expr),
        },
        HirObjectField {
            key: HirObjectKey::Ident(a_field),
            value: Some(HirExpression {
                id: HirId(6),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(numerus),
                span,
            }),
        },
    ];
    let record_expr = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Literal(HirLiteral::Nil),
                ty: Some(record_ty),
                span,
            }),
            target: record_ty,
            entries: Some(obj_fields),
        },
        ty: Some(record_ty),
        span,
    };
    let caller = HirFunction {
        name: caller_sym,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(record_ty),
        err_ty: Some(textus),
        body: Some(HirBlock::simple(vec![], Some(Box::new(record_expr)), span)),
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(60),
            kind: HirItemKind::Function(Box::new(caller)),
            annotations: vec![],
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let hir_ref: &'static HirModule = Box::leak(Box::new(hir));
    let codegen = crate::SwiftCodegen::new(hir_ref, table, Box::leak(Box::new(interner)));
    codegen.prepare_record_type_names();

    let HirItemKind::Function(caller_fn) = &hir_ref.items[0].kind else {
        unreachable!();
    };
    let mut writer = radix_codegen_shared::CodeWriter::new();
    crate::decl::generate_function(&codegen, DefId(60), caller_fn, &mut writer)
        .expect("failable caller function emits");
    let emitted = writer.finish();
    assert!(
        emitted.contains("try ({ () throws -> __FaberRecord0 in "),
        "{emitted}"
    );
}
