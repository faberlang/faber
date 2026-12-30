//! Typed `ConversioFault` delivery for the Swift conversion sites: direct
//! and union channels throw the fault member, every other channel keeps its
//! text, trap, recovery, or nominal-throw spelling.

use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirCatch, HirConversionTarget, HirEnum, HirExpression, HirExpressionKind,
    HirId, HirItem, HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind, HirVariant,
    HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

const CF_DEF: DefId = DefId(10);
const APP_DEF: DefId = DefId(20);

struct Tys {
    text: TypeId,
    int: TypeId,
    u8_ty: TypeId,
    float: TypeId,
    inf: TypeId,
    saturating_u16: TypeId,
    cf: TypeId,
    bad_cf: TypeId,
    union: TypeId,
    cf_enum: HirEnum,
    err_name: radix_lexer::Symbol,
    oops: radix_lexer::Symbol,
}

fn fault_variant(
    def_id: DefId,
    name: radix_lexer::Symbol,
    failed_name: radix_lexer::Symbol,
    from_name: radix_lexer::Symbol,
    to_name: radix_lexer::Symbol,
    text: TypeId,
) -> HirVariant {
    let fields = if name == failed_name {
        vec![]
    } else {
        vec![
            HirVariantField {
                name: from_name,
                ty: text,
                span: Span::new(0, 0),
            },
            HirVariantField {
                name: to_name,
                ty: text,
                span: Span::new(0, 0),
            },
        ]
    };
    HirVariant {
        def_id,
        name,
        fields,
        span: Span::new(0, 0),
    }
}

fn build_fixture(types: &mut TypeTable, interner: &mut Interner) -> (Tys, Vec<HirItem>) {
    let text = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let float = types.primitive(Primitive::Float);
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let saturating_u16 = types.intern(Type::SaturatingWord(NumericWidth::U16));
    let cf = types.intern(Type::Enum(CF_DEF));
    let app = types.intern(Type::Enum(APP_DEF));
    let bad_cf = types.intern(Type::Enum(DefId(30)));
    let union = types.intern(Type::Union(vec![cf, app]));

    let cf_name = interner.intern("ConversioFault");
    let failed_name = interner.intern("Failed");
    let oor_name = interner.intern("OutOfRange");
    let from_name = interner.intern("from");
    let to_name = interner.intern("to");
    let app_name = interner.intern("AppError");
    let bad_variant_name = interner.intern("Bad");
    let err_name = interner.intern("err");
    let oops = interner.intern("oops");

    let proper = |def_id, name| HirVariant {
        def_id,
        name,
        fields: vec![
            HirVariantField {
                name: from_name,
                ty: text,
                span: Span::new(0, 0),
            },
            HirVariantField {
                name: to_name,
                ty: text,
                span: Span::new(0, 0),
            },
        ],
        span: Span::new(0, 0),
    };
    let cf_enum = HirEnum {
        name: cf_name,
        type_params: vec![],
        commune_fields: vec![],
        variants: vec![proper(DefId(11), failed_name), proper(DefId(12), oor_name)],
    };
    let item = |id, def_id, kind| HirItem {
        id: HirId(id),
        def_id,
        annotations: vec![],
        kind,
        span: Span::new(0, 0),
    };
    let items = vec![
        item(1, CF_DEF, HirItemKind::Enum(cf_enum.clone())),
        item(
            2,
            APP_DEF,
            HirItemKind::Enum(HirEnum {
                name: app_name,
                type_params: vec![],
                commune_fields: vec![],
                variants: vec![HirVariant {
                    def_id: DefId(21),
                    name: bad_variant_name,
                    fields: vec![],
                    span: Span::new(0, 0),
                }],
            }),
        ),
        // Same name, wrong shape: `Failed` carries no payload, so this enum
        // must never validate as the fault channel.
        item(
            3,
            DefId(30),
            HirItemKind::Enum(HirEnum {
                name: cf_name,
                type_params: vec![],
                commune_fields: vec![],
                variants: vec![
                    fault_variant(
                        DefId(31),
                        failed_name,
                        failed_name,
                        from_name,
                        to_name,
                        text,
                    ),
                    proper(DefId(32), oor_name),
                ],
            }),
        ),
    ];
    (
        Tys {
            text,
            int,
            u8_ty,
            float,
            inf,
            saturating_u16,
            cf,
            bad_cf,
            union,
            cf_enum,
            err_name,
            oops,
        },
        items,
    )
}

fn with_codegen<R>(
    entry: impl FnOnce(&Tys) -> Option<HirBlock>,
    run: impl FnOnce(&SwiftCodegen<'_>, &Tys, &'static HirModule) -> R,
) -> R {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (tys, items) = build_fixture(&mut types, &mut interner);
    let hir: &'static HirModule = Box::leak(Box::new(HirModule {
        items,
        entry: entry(&tys),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let interner: &'static Interner = Box::leak(Box::new(interner));
    let codegen = SwiftCodegen::new(hir, &types, interner);
    run(&codegen, &tys, hir)
}

fn lit(id: u32, literal: HirLiteral, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(literal),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn in_handler(codegen: &SwiftCodegen<'_>, err_ty: TypeId) {
    codegen.handler_depth.set(1);
    codegen.replace_current_err_ty(Some(err_ty));
}

fn convert(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
) -> String {
    let mut writer = CodeWriter::new();
    crate::expr::control::generate_conversio_expr(
        codegen,
        source,
        &HirConversionTarget::Type(target_ty),
        &[],
        recovery,
        &mut writer,
    )
    .unwrap();
    writer.finish()
}

fn convert_inf(
    codegen: &SwiftCodegen<'_>,
    tys: &Tys,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
) -> String {
    let mut writer = CodeWriter::new();
    let handled = crate::expr::inf::try_generate_conversio(
        codegen,
        source,
        tys.inf,
        &[],
        recovery,
        &mut writer,
    )
    .unwrap();
    assert!(handled, "the inf conversion must be lowered");
    writer.finish()
}

#[test]
fn text_parse_throws_typed_conversio_fault_direct_and_union() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            for err_ty in [tys.cf, tys.union] {
                in_handler(codegen, err_ty);
                let source = lit(1, HirLiteral::Int(0), tys.text);
                let out = convert(codegen, &source, tys.int, None);
                assert!(out.starts_with("try ({"), "{out}");
                assert!(
                    out.contains("throw ConversioFault.Failed(from: \"text\", to: \"integer\")"),
                    "{out}"
                );
                assert!(
                    out.contains(
                        "throw ConversioFault.OutOfRange(from: \"text\", to: \"integer\")"
                    ),
                    "{out}"
                );
                assert!(!out.contains("FaberRuntimeError"), "{out}");
            }
        },
    );
}

#[test]
fn checked_integer_conversion_throws_typed_out_of_range_direct_and_union() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            for err_ty in [tys.cf, tys.union] {
                in_handler(codegen, err_ty);
                let source = lit(1, HirLiteral::Int(300), tys.int);
                let out = convert(codegen, &source, tys.u8_ty, None);
                assert!(out.contains("UInt8(exactly: 300)"), "{out}");
                assert!(
                    out.contains(
                        "throw ConversioFault.OutOfRange(from: \"integer\", to: \"integer\")"
                    ),
                    "{out}"
                );
                assert!(!out.contains("FaberRuntimeError"), "{out}");
            }
        },
    );
}

#[test]
fn saturating_word_conversion_throws_typed_out_of_range_direct_and_union() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            for err_ty in [tys.cf, tys.union] {
                in_handler(codegen, err_ty);
                let source = lit(1, HirLiteral::Int(300), tys.saturating_u16);
                let out = convert(codegen, &source, tys.int, None);
                assert!(
                    out.contains(
                        "throw ConversioFault.OutOfRange(from: \"integer\", to: \"integer\")"
                    ),
                    "{out}"
                );
                assert!(!out.contains("FaberRuntimeError"), "{out}");
            }
        },
    );
}

#[test]
fn float_integer_conversion_throws_typed_out_of_range_direct_and_union() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            for err_ty in [tys.cf, tys.union] {
                in_handler(codegen, err_ty);
                let source = lit(1, HirLiteral::Float(1e300), tys.float);
                let out = convert(codegen, &source, tys.int, None);
                assert!(out.contains("throws -> Int in"), "{out}");
                assert!(
                    out.contains(
                        "throw ConversioFault.OutOfRange(from: \"float\", to: \"integer\")"
                    ),
                    "{out}"
                );
                assert!(!out.contains("FaberRuntimeError"), "{out}");
            }
        },
    );
}

#[test]
fn inf_conversions_throw_typed_faults_direct_and_union() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            for err_ty in [tys.cf, tys.union] {
                in_handler(codegen, err_ty);
                let float_source = lit(1, HirLiteral::Float(1e300), tys.float);
                let out = convert_inf(codegen, tys, &float_source, None);
                assert!(out.starts_with("try ({"), "{out}");
                assert!(out.contains("faberMFromDouble(Double("), "{out}");
                assert!(
                    out.contains(
                        "throw ConversioFault.OutOfRange(from: \"float\", to: \"integer\")"
                    ),
                    "{out}"
                );
                assert!(!out.contains("faberFailOr"), "{out}");

                let text_source = lit(2, HirLiteral::Int(0), tys.text);
                let out = convert_inf(codegen, tys, &text_source, None);
                assert!(out.starts_with("try ({"), "{out}");
                assert!(out.contains("faberMParse("), "{out}");
                assert!(
                    out.contains("throw ConversioFault.Failed(from: \"text\", to: \"integer\")"),
                    "{out}"
                );
                assert!(!out.contains("faberFailOr"), "{out}");
            }
        },
    );
}

#[test]
fn handled_catch_receives_thrown_conversio_fault_direct_and_union() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            for (err_ty, reconstruction) in [
                (tys.cf, "error as! ConversioFault"),
                (
                    tys.union,
                    "__U_ConversioFault_AppError.ConversioFault(_fabm)",
                ),
            ] {
                let conversion = HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::Conversion {
                        source: Box::new(lit(2, HirLiteral::Int(0), tys.text)),
                        target: HirConversionTarget::Type(tys.int),
                        params: vec![],
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    ty: Some(tys.int),
                    span: Span::new(0, 0),
                };
                let body = HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(3),
                        kind: HirStatementKind::Expr(conversion),
                        span: Span::new(0, 0),
                    }],
                    None,
                    Span::new(0, 0),
                );
                let catch = HirCatch {
                    binding_def_id: DefId(40),
                    binding_name: tys.err_name,
                    binding_ty: Some(err_ty),
                    body: HirBlock::simple(vec![], None, Span::new(0, 0)),
                    span: Span::new(0, 0),
                };
                let mut writer = CodeWriter::new();
                crate::expr::control::generate_handled_expr(codegen, &body, &catch, &mut writer)
                    .unwrap();
                let out = writer.finish();
                assert!(
                    out.contains("throw ConversioFault.Failed(from: \"text\", to: \"integer\")"),
                    "{out}"
                );
                assert!(out.contains(reconstruction), "{out}");
            }
        },
    );
}

#[test]
fn handler_only_conversio_fault_binding_gets_error_conformance() {
    let entry = |tys: &Tys| {
        let handled = |id: u32, binding_def: DefId, binding_ty: TypeId| {
            let stmt = HirStatement {
                id: HirId(id + 100),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(id),
                    kind: HirExpressionKind::Handled {
                        body: HirBlock::simple(vec![], None, Span::new(0, 0)),
                        catch: Box::new(HirCatch {
                            binding_def_id: binding_def,
                            binding_name: tys.err_name,
                            binding_ty: Some(binding_ty),
                            body: HirBlock::simple(vec![], None, Span::new(0, 0)),
                            span: Span::new(0, 0),
                        }),
                    },
                    ty: None,
                    span: Span::new(0, 0),
                }),
                span: Span::new(0, 0),
            };
            stmt
        };
        Some(HirBlock::simple(
            vec![
                handled(1, DefId(40), tys.cf),
                handled(2, DefId(41), tys.union),
            ],
            None,
            Span::new(0, 0),
        ))
    };
    with_codegen(entry, |codegen, tys, hir| {
        let enum_spelling = |codegen: &SwiftCodegen<'_>| {
            let mut writer = CodeWriter::new();
            crate::decl::generate_enum(codegen, &tys.cf_enum, CF_DEF, &mut writer).unwrap();
            writer.finish()
        };
        assert!(
            !enum_spelling(codegen).contains("enum ConversioFault: Error"),
            "no conformance before collection"
        );
        codegen.collect_error_type_defs(hir);
        assert!(codegen.is_error_type(CF_DEF));
        assert!(
            enum_spelling(codegen).contains("enum ConversioFault: Error"),
            "handler-only binding must emit Error conformance"
        );
        assert!(
            !codegen.is_error_type(APP_DEF),
            "only the fault member is collected from a union channel"
        );
    });
}

#[test]
fn text_channel_keeps_existing_spellings_under_handler() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            in_handler(codegen, tys.text);
            let text_source = lit(1, HirLiteral::Int(0), tys.text);
            let out = convert(codegen, &text_source, tys.int, None);
            assert!(
                out.contains(
                    "throw FaberRuntimeError.error(\"text to integer conversion failed\")"
                ),
                "{out}"
            );
            assert!(
                out.contains(
                    "throw FaberRuntimeError.error(\"text to integer conversion out of range\")"
                ),
                "{out}"
            );

            let int_source = lit(2, HirLiteral::Int(300), tys.int);
            let out = convert(codegen, &int_source, tys.u8_ty, None);
            assert!(
                out.contains("throw FaberRuntimeError.error(\"integer conversion out of range\")"),
                "{out}"
            );

            let float_source = lit(3, HirLiteral::Float(1e300), tys.float);
            let out = convert(codegen, &float_source, tys.int, None);
            assert!(
                out.contains(
                    "throw FaberRuntimeError.error(\"float to integer conversion out of range\")"
                ),
                "{out}"
            );

            // The `inf` sites had no text channel: off the fault channel they
            // keep their `faberFailOr` traps even inside a handler.
            let out = convert_inf(codegen, tys, &float_source, None);
            assert!(
                out.contains("faberFailOr(\"float to integer conversion out of range\", 65)"),
                "{out}"
            );
            let out = convert_inf(codegen, tys, &text_source, None);
            assert!(
                out.contains("faberFailOr(\"text to integer conversion failed\", 65)"),
                "{out}"
            );
            assert!(!out.contains("ConversioFault."), "{out}");
        },
    );
}

#[test]
fn bad_shape_conversio_fault_name_keeps_text_channel() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            in_handler(codegen, tys.bad_cf);
            let text_source = lit(1, HirLiteral::Int(0), tys.text);
            let out = convert(codegen, &text_source, tys.int, None);
            assert!(
                out.contains(
                    "throw FaberRuntimeError.error(\"text to integer conversion failed\")"
                ),
                "{out}"
            );
            assert!(!out.contains("ConversioFault.Failed"), "{out}");

            let int_source = lit(2, HirLiteral::Int(300), tys.int);
            let out = convert(codegen, &int_source, tys.u8_ty, None);
            assert!(
                out.contains("throw FaberRuntimeError.error(\"integer conversion out of range\")"),
                "{out}"
            );
            assert!(!out.contains("ConversioFault.OutOfRange"), "{out}");
        },
    );
}

#[test]
fn recovery_keeps_existing_spellings_on_conversio_channel() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            in_handler(codegen, tys.cf);
            let recovery = lit(9, HirLiteral::Int(7), tys.int);

            let text_source = lit(1, HirLiteral::Int(0), tys.text);
            let out = convert(codegen, &text_source, tys.int, Some(&recovery));
            assert!(out.contains("?? 7"), "{out}");
            assert!(!out.contains("ConversioFault."), "{out}");

            let int_source = lit(2, HirLiteral::Int(300), tys.int);
            let out = convert(codegen, &int_source, tys.u8_ty, Some(&recovery));
            assert!(out.contains("UInt8(exactly: 300) ?? 7"), "{out}");
            assert!(!out.contains("ConversioFault."), "{out}");

            let float_source = lit(3, HirLiteral::Float(1e300), tys.float);
            let out = convert(codegen, &float_source, tys.int, Some(&recovery));
            assert!(out.contains("return 7"), "{out}");
            assert!(!out.contains("ConversioFault."), "{out}");

            let out = convert_inf(codegen, tys, &float_source, Some(&recovery));
            assert!(out.contains("?? 7"), "{out}");
            assert!(!out.contains("ConversioFault."), "{out}");

            let out = convert_inf(codegen, tys, &text_source, Some(&recovery));
            assert!(out.contains("?? 7"), "{out}");
            assert!(!out.contains("ConversioFault."), "{out}");
        },
    );
}

#[test]
fn non_throwing_frame_keeps_traps_on_conversio_channel() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            // Even with a stale fault channel installed, a frame that cannot
            // throw keeps the conversion traps exactly as before.
            codegen.replace_current_err_ty(Some(tys.cf));
            assert!(!codegen.can_throw());

            let text_source = lit(1, HirLiteral::Int(0), tys.text);
            let out = convert(codegen, &text_source, tys.int, None);
            assert!(
                out.contains("faberFail(\"text to integer conversion failed\", 65)"),
                "{out}"
            );
            assert!(
                out.contains("faberFail(\"text to integer conversion out of range\", 65)"),
                "{out}"
            );

            let int_source = lit(2, HirLiteral::Int(300), tys.int);
            let out = convert(codegen, &int_source, tys.u8_ty, None);
            assert!(
                out.contains("faberFail(\"integer conversion out of range\", 65)"),
                "{out}"
            );

            let float_source = lit(3, HirLiteral::Float(1e300), tys.float);
            let out = convert(codegen, &float_source, tys.int, None);
            assert!(
                out.contains("faberFail(\"float to integer conversion out of range\", 65)"),
                "{out}"
            );
            assert!(!out.contains("throws ->"), "{out}");

            let out = convert_inf(codegen, tys, &float_source, None);
            assert!(
                out.contains("faberFailOr(\"float to integer conversion out of range\", 65)"),
                "{out}"
            );
            let out = convert_inf(codegen, tys, &text_source, None);
            assert!(
                out.contains("faberFailOr(\"text to integer conversion failed\", 65)"),
                "{out}"
            );
            assert!(!out.contains("throw ConversioFault."), "{out}");
        },
    );
}

#[test]
fn nominal_and_text_throws_keep_existing_spellings() {
    with_codegen(
        |_| None,
        |codegen, tys, _| {
            // A nominal (enum-typed) throw still emits the value directly: the
            // fault channel does not reroute authored throws.
            let nominal_throw = HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Throw(Box::new(lit(2, HirLiteral::Int(0), tys.cf))),
                ty: None,
                span: Span::new(0, 0),
            };
            let mut writer = CodeWriter::new();
            crate::expr::generate_expr(codegen, &nominal_throw, &mut writer).unwrap();
            let out = writer.finish();
            assert_eq!(out, "throw 0");
            assert!(!out.contains("FaberRuntimeError"), "{out}");

            let text_throw = HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Throw(Box::new(lit(
                    4,
                    HirLiteral::String(tys.oops),
                    tys.text,
                ))),
                ty: None,
                span: Span::new(0, 0),
            };
            let mut writer = CodeWriter::new();
            crate::expr::generate_expr(codegen, &text_throw, &mut writer).unwrap();
            assert_eq!(writer.finish(), "throw FaberRuntimeError.error(\"oops\")");
        },
    );
}
