use super::handled_parse_channel;

#[test]
fn byte_value_boxing_borrows_the_source() {
    use super::super::{ExprEmitPolicy, ExprEmitter, generate_conversion_expr_with_emitter};
    use crate::module::RustCodegen;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{
        HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, TypeTable};

    let mut interner = Interner::new();
    let payload = interner.intern("80 ff 00");
    let mut types = TypeTable::new();
    let bytes = types.primitive(Primitive::Bytes);
    let value = types.primitive(Primitive::Value);
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Bytes(payload)),
        ty: Some(bytes),
        span: Span::default(),
    };
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_conversion_expr_with_emitter(
        &mut emitter,
        &source,
        &HirConversionTarget::Type(value),
        &[],
        None,
        Some(value),
    )
    .expect("byte boxing should emit");
    let code = writer.finish();
    assert!(code.contains(".iter().map(|&__b| __b as i64)"), "{code}");
    assert!(!code.contains(".into_iter()"), "{code}");
}

#[test]
fn typed_handled_parse_refuses_without_recovery() {
    let error = handled_parse_channel(false, true, false).unwrap_err();
    assert!(error.args.iter().any(
        |arg| arg.name == "issue" && arg.value == "rust_typed_handled_parse_conversion_not_yet"
    ));
    assert!(handled_parse_channel(true, true, false).is_ok());
    assert!(handled_parse_channel(false, true, true).is_ok());
    assert!(handled_parse_channel(false, false, false).is_ok());
}

#[test]
fn handled_conversion_uses_local_error_channel() {
    use super::super::ExprEmitPolicy;
    use crate::types::throw_payload_stringifies;
    use radix_types::{Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let typed = types.intern(Type::Error);
    let base = ExprEmitPolicy::new(false, false, false);
    let local_text = base.with_handled_result_label("outer", Some(text));
    let local_typed = local_text.with_handled_result_label("inner", Some(typed));
    assert!(throw_payload_stringifies(
        local_text.conversion_err_ty(Some(typed)),
        &types
    ));
    assert!(!throw_payload_stringifies(
        local_typed.conversion_err_ty(None),
        &types
    ));
    assert!(handled_parse_channel(false, true, false).is_err());
    assert!(handled_parse_channel(true, true, false).is_ok());
    assert!(throw_payload_stringifies(
        base.conversion_err_ty(Some(text)),
        &types
    ));
    assert!(throw_payload_stringifies(
        local_text
            .with_handled_result_label("inner", None)
            .conversion_err_ty(Some(typed)),
        &types
    ));
}

#[test]
fn typed_handled_conversion_refuses_only_unrecovered_typed_channels() {
    use super::handled_conversion_channel;
    let error = handled_conversion_channel(false, true, false).unwrap_err();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_typed_handled_conversion_not_yet")
    );
    assert!(handled_conversion_channel(true, true, false).is_ok());
    assert!(handled_conversion_channel(false, true, true).is_ok());
    assert!(handled_conversion_channel(false, false, false).is_ok());
}

#[test]
fn typed_handled_conversion_routes_gate_failable_families() {
    use super::super::{
        ExprEmitPolicy, ExprEmitter, convert::generate_conversion_expr_with_emitter,
    };
    use crate::module::RustCodegen;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{
        DefId, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let typed = types.intern(Type::Error);
    let text = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let instant = types.primitive(Primitive::Instant);
    let value = types.primitive(Primitive::Value);
    let bytes = types.primitive(Primitive::Bytes);
    let list = types.array(int);
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let count = types.intern_index(IndexExpr::Literal(2));
    let words = types.bits(radix_types::BitsWidth::B64);
    let pages = types.pages(count);
    let mut interner = Interner::new();
    let literal = interner.intern("42");
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    for (source_ty, target, issue) in [
        (text, int, "rust_typed_handled_parse_conversion_not_yet"),
        (text, inf, "rust_typed_handled_parse_conversion_not_yet"),
        (float, int, "rust_typed_handled_conversion_not_yet"),
        (text, d64, "rust_typed_handled_parse_conversion_not_yet"),
        (float, d64, "rust_typed_handled_conversion_not_yet"),
        (text, instant, "rust_typed_handled_conversion_not_yet"),
        (text, words, "rust_typed_handled_conversion_not_yet"),
        (bytes, pages, "rust_typed_handled_conversion_not_yet"),
        (value, list, "rust_typed_handled_conversion_not_yet"),
        (float, inf, "rust_typed_handled_conversion_not_yet"),
        (d64, int, "rust_typed_handled_conversion_not_yet"),
    ] {
        let source = HirExpression {
            id: HirId(0),
            kind: if source_ty == text {
                HirExpressionKind::Literal(HirLiteral::String(literal))
            } else if source_ty == float {
                HirExpressionKind::Literal(HirLiteral::Float(42.0))
            } else {
                HirExpressionKind::Path(DefId(0))
            },
            ty: Some(source_ty),
            span: Span::new(0, 0),
        };
        let recovery = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(DefId(1)),
            ty: Some(target),
            span: Span::new(0, 0),
        };
        for (channel, recovered) in [(typed, false), (typed, true), (text, false)] {
            let mut writer = CodeWriter::new();
            let policy = ExprEmitPolicy::new(false, false, false)
                .with_handled_result_label("handler", Some(channel));
            let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
            let result = generate_conversion_expr_with_emitter(
                &mut emitter,
                &source,
                &HirConversionTarget::Type(target),
                &[],
                recovered.then_some(&recovery),
                Some(target),
            );
            if channel == typed && !recovered {
                let err = result.unwrap_err();
                assert!(
                    err.args
                        .iter()
                        .any(|arg| arg.name == "issue" && arg.value == issue),
                    "{source_ty:?} -> {target:?}: {err:?}"
                );
            } else {
                assert!(result.is_ok(), "{source_ty:?} -> {target:?}: {result:?}");
            }
        }
    }
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
        ty: Some(int),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(typed));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    assert!(
        generate_conversion_expr_with_emitter(
            &mut emitter,
            &source,
            &HirConversionTarget::Type(text),
            &[],
            None,
            Some(text)
        )
        .is_ok()
    );
}

#[test]
fn fault_info_from_message_extracts_labels_and_variant() {
    use super::fault_info_from_message;

    assert_eq!(
        fault_info_from_message("integer to character code point failed"),
        ("Failed", "integer", "character")
    );
    assert_eq!(
        fault_info_from_message("float to integer conversion out of range"),
        ("OutOfRange", "float", "integer")
    );
    assert_eq!(
        fault_info_from_message("words list length mismatch"),
        ("Failed", "list", "words")
    );
    assert_eq!(
        fault_info_from_message("pages w32 list length mismatch"),
        ("Failed", "list", "pages")
    );
    assert_eq!(
        fault_info_from_message("no enum member has this value"),
        ("Failed", "integer", "enum")
    );
    assert_eq!(
        fault_info_from_message("invalid words hex"),
        ("Failed", "text", "words")
    );
}

#[test]
fn conversio_fault_direct_and_union_channels_lower_without_refusal() {
    use super::super::{
        ExprEmitPolicy, ExprEmitter, convert::generate_conversion_expr_with_emitter,
    };
    use crate::module::RustCodegen;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{
        DefId, HirConversionTarget, HirEnum, HirExpression, HirExpressionKind, HirId, HirItem,
        HirItemKind, HirLiteral, HirModule, HirVariant, HirVariantField,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let one = types.intern_index(IndexExpr::Literal(1));
    let char_ty = types.intern(Type::BoundedString { capacity: one });
    let cf_def = DefId(10);
    let app_def = DefId(20);
    let cf_ty = types.intern(Type::Enum(cf_def));
    let app_ty = types.intern(Type::Enum(app_def));
    let union_ty = types.intern(Type::Union(vec![cf_ty, app_ty]));
    let bad_cf_def = DefId(30);
    let bad_cf_ty = types.intern(Type::Enum(bad_cf_def));

    let mut interner = Interner::new();
    let cf_name = interner.intern("ConversioFault");
    let failed_name = interner.intern("Failed");
    let range_name = interner.intern("OutOfRange");
    let from_name = interner.intern("from");
    let to_name = interner.intern("to");
    let app_name = interner.intern("AppError");
    let bad_variant = interner.intern("Bad");
    let code_sym = interner.intern("code");
    let text_lit = interner.intern("42");

    let make_fault_variant = |def_id, name| HirVariant {
        def_id: DefId(def_id),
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

    let module = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: cf_def,
                annotations: vec![],
                kind: HirItemKind::Enum(HirEnum {
                    name: cf_name,
                    type_params: vec![],
                    commune_fields: vec![],
                    variants: vec![
                        make_fault_variant(11, failed_name),
                        make_fault_variant(12, range_name),
                    ],
                }),
                span: Span::new(0, 0),
            },
            HirItem {
                id: HirId(4),
                def_id: app_def,
                annotations: vec![],
                kind: HirItemKind::Enum(HirEnum {
                    name: app_name,
                    type_params: vec![],
                    commune_fields: vec![],
                    variants: vec![HirVariant {
                        def_id: DefId(21),
                        name: bad_variant,
                        fields: vec![],
                        span: Span::new(0, 0),
                    }],
                }),
                span: Span::new(0, 0),
            },
            HirItem {
                id: HirId(6),
                def_id: bad_cf_def,
                annotations: vec![],
                kind: HirItemKind::Enum(HirEnum {
                    name: cf_name,
                    type_params: vec![],
                    commune_fields: vec![],
                    variants: vec![HirVariant {
                        def_id: DefId(31),
                        name: failed_name,
                        fields: vec![],
                        span: Span::new(0, 0),
                    }],
                }),
                span: Span::new(0, 0),
            },
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let source = HirExpression {
        id: HirId(100),
        kind: HirExpressionKind::Literal(HirLiteral::Int(65)),
        ty: Some(u32_ty),
        span: Span::new(0, 0),
    };

    // Direct ConversioFault in do/catch.
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false)
        .with_handled_result_label("fac_result", Some(cf_ty));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    generate_conversion_expr_with_emitter(
        &mut emitter,
        &source,
        &HirConversionTarget::Type(char_ty),
        &[code_sym],
        None,
        Some(char_ty),
    )
    .expect("direct ConversioFault handled conversion must lower");
    let emitted = writer.finish();
    assert!(
        emitted.contains("ConversioFault::Failed { from: String::from(\"integer\"), to: String::from(\"character\") }"),
        "{emitted}"
    );
    assert!(
        emitted.contains("break 'fac_result Err(fac_err)"),
        "{emitted}"
    );

    // Nominal union containing ConversioFault in do/catch.
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false)
        .with_handled_result_label("fac_result", Some(union_ty));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    generate_conversion_expr_with_emitter(
        &mut emitter,
        &source,
        &HirConversionTarget::Type(char_ty),
        &[code_sym],
        None,
        Some(char_ty),
    )
    .expect("union ConversioFault handled conversion must lower");
    let emitted = writer.finish();
    assert!(
        emitted.contains("::ConversioFault(ConversioFault::Failed { from: String::from(\"integer\"), to: String::from(\"character\") })"),
        "{emitted}"
    );

    // Unrelated enum with the same name but wrong shape still refuses.
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false)
        .with_handled_result_label("fac_result", Some(bad_cf_ty));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    let err = generate_conversion_expr_with_emitter(
        &mut emitter,
        &source,
        &HirConversionTarget::Type(char_ty),
        &[code_sym],
        None,
        Some(char_ty),
    )
    .unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_typed_handled_conversion_not_yet"),
        "{err:?}"
    );

    // Direct ConversioFault for text -> int parse inside do/catch.
    let text_source = HirExpression {
        id: HirId(101),
        kind: HirExpressionKind::Literal(HirLiteral::String(text_lit)),
        ty: Some(text),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false)
        .with_handled_result_label("fac_result", Some(cf_ty));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    generate_conversion_expr_with_emitter(
        &mut emitter,
        &text_source,
        &HirConversionTarget::Type(int_ty),
        &[],
        None,
        Some(int_ty),
    )
    .expect("direct ConversioFault handled parse conversion must lower");
    let emitted = writer.finish();
    assert!(
        emitted.contains(
            "ConversioFault::Failed { from: String::from(\"text\"), to: String::from(\"integer\") }"
        ),
        "{emitted}"
    );
    assert!(
        emitted.contains("ConversioFault::OutOfRange { from: String::from(\"text\"), to: String::from(\"integer\") }"),
        "{emitted}"
    );
    assert!(
        emitted.contains("break 'fac_result Err(fac_err)"),
        "{emitted}"
    );
}

#[test]
fn handled_native_width_text_parse_matches_result_type() {
    use super::super::{
        ExprEmitPolicy, ExprEmitter, convert::generate_conversion_expr_with_emitter, generate_expr,
    };
    use crate::module::RustCodegen;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{
        DefId, HirBlock, HirCatch, HirConversionTarget, HirExpression, HirExpressionKind, HirId,
        HirItem, HirItemKind, HirLiteral, HirModule, HirStruct,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{NumericWidth, Primitive, TypeTable};

    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let signed = types.primitive(Primitive::Signed);
    let unsigned = types.primitive(Primitive::Unsigned);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let i16_ty = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);

    let mut interner = Interner::new();
    let raw_sym = interner.intern("raw");
    let err_sym = interner.intern("err");
    let hex_sym = interner.intern("hex");
    let span = Span::new(0, 0);
    let make_dummy_item = |id, def_id, name| HirItem {
        id: HirId(id),
        def_id: DefId(def_id),
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name,
            type_params: vec![],
            fields: vec![],
            methods: vec![],
            implements: vec![],
        }),
        span,
    };
    let module = HirModule {
        items: vec![
            make_dummy_item(1, 1, raw_sym),
            make_dummy_item(2, 2, err_sym),
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let raw_source = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(text),
        span,
    };

    let make_handled = |conv_ty, handled_ty, fallback: u64| HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Handled {
            body: HirBlock::simple(
                vec![],
                Some(Box::new(HirExpression {
                    id: HirId(20),
                    kind: HirExpressionKind::Conversion {
                        source: Box::new(raw_source.clone()),
                        target: HirConversionTarget::Type(conv_ty),
                        params: vec![],
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    ty: Some(handled_ty),
                    span,
                })),
                span,
            ),
            catch: Box::new(HirCatch {
                binding_def_id: DefId(2),
                binding_name: err_sym,
                binding_ty: Some(text),
                body: HirBlock::simple(
                    vec![],
                    Some(Box::new(HirExpression {
                        id: HirId(21),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(fallback)),
                        ty: Some(handled_ty),
                        span,
                    })),
                    span,
                ),
                span,
            }),
        },
        ty: Some(handled_ty),
        span,
    };

    let mut functions = String::new();
    let mut fn_index = 0;

    // 1. Same-width handled parses keep Ok::<W, _> with parse::<W>() and no redundant cast.
    for (target_ty, rust_ty, valid_input, bad_input) in [
        (u8_ty, "u8", "255", "256"),
        (i8_ty, "i8", "-128", "128"),
        (u16_ty, "u16", "65535", "65536"),
        (i16_ty, "i16", "-32768", "32768"),
        (u32_ty, "u32", "4294967295", "4294967296"),
        (i32_ty, "i32", "-2147483648", "2147483648"),
        (u64_ty, "u64", "42", "bad"),
        (i64_ty, "i64", "-42", "bad"),
    ] {
        let handled = make_handled(target_ty, target_ty, 0);
        let mut writer = CodeWriter::new();
        generate_expr(&codegen, &handled, &types, &mut writer, false, false, false)
            .expect("same-width handled parse should emit");
        let emitted = writer.finish();
        assert!(
            emitted.contains(&format!("Ok::<{rust_ty}, _>(")),
            "expected Ok::<{rust_ty}, _>( in {emitted}"
        );
        assert!(
            emitted.contains(&format!(".parse::<{rust_ty}>()")),
            "expected .parse::<{rust_ty}>() in {emitted}"
        );
        assert!(
            !emitted.contains(&format!(") as {rust_ty}")),
            "unexpected self-cast in {emitted}"
        );
        let body = emitted.replace("l_raw", "raw");
        functions.push_str(&format!(
            "fn f{fn_index}(raw: String) -> {rust_ty} {{ {body} }}\n"
        ));
        functions.push_str(&format!(
            "fn check_{fn_index}() {{ assert_eq!(f{fn_index}(\"{valid_input}\".into()), {valid_input}_{rust_ty}); assert_eq!(f{fn_index}(\"{bad_input}\".into()), 0_{rust_ty}); }}\n"
        ));
        fn_index += 1;
    }

    // 2. Widened handled parses (both retyped conversion expr.ty and unretyped
    //    body.expr.ty in write_handled_success) emit matching Ok::<wider, _>(...)
    //    without i64/u32 mismatches.
    for (target_ty, parse_rust, result_ty, result_rust, valid_input, expected_val, bad_input) in [
        (
            u32_ty,
            "u32",
            signed,
            "i64",
            "4294967295",
            "4294967295_i64",
            "4294967296",
        ),
        (
            i32_ty,
            "i32",
            signed,
            "i64",
            "-2147483648",
            "-2147483648_i64",
            "2147483648",
        ),
        (u8_ty, "u8", signed, "i64", "255", "255_i64", "256"),
        (i8_ty, "i8", i32_ty, "i32", "-128", "-128_i32", "128"),
        (
            u16_ty,
            "u16",
            unsigned,
            "u64",
            "65535",
            "65535_u64",
            "65536",
        ),
        (
            u32_ty,
            "u32",
            unsigned,
            "u64",
            "4294967295",
            "4294967295_u64",
            "-1",
        ),
    ] {
        for retyped in [true, false] {
            let mut handled = make_handled(target_ty, result_ty, 0);
            if !retyped
                && let HirExpressionKind::Handled { body, .. } = &mut handled.kind
                && let Some(tail) = body.expr.as_deref_mut()
            {
                tail.ty = Some(target_ty);
            }
            let mut writer = CodeWriter::new();
            generate_expr(&codegen, &handled, &types, &mut writer, false, false, false)
                .expect("widened handled parse should emit");
            let emitted = writer.finish();
            assert!(
                emitted.contains(&format!("Ok::<{result_rust}, _>(")),
                "expected Ok::<{result_rust}, _>( in {emitted}"
            );
            assert!(
                emitted.contains(&format!(".parse::<{parse_rust}>()")),
                "expected .parse::<{parse_rust}>() in {emitted}"
            );
            assert!(
                emitted.contains(&format!(" as {result_rust}")),
                "expected widening cast to {result_rust} in {emitted}"
            );
            let body = emitted.replace("l_raw", "raw");
            functions.push_str(&format!(
                "fn f{fn_index}(raw: String) -> {result_rust} {{ {body} }}\n"
            ));
            functions.push_str(&format!(
                "fn check_{fn_index}() {{ assert_eq!(f{fn_index}(\"{valid_input}\".into()), {expected_val}); assert_eq!(f{fn_index}(\"{bad_input}\".into()), 0_{result_rust}); }}\n"
            ));
            fn_index += 1;
        }
    }

    // 3. Radix parse and recovery fallback also widen to result_ty.
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false)
        .with_handled_result_label("fac_result", Some(text));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    generate_conversion_expr_with_emitter(
        &mut emitter,
        &raw_source,
        &HirConversionTarget::Type(u32_ty),
        &[hex_sym],
        None,
        Some(signed),
    )
    .expect("widened radix parse should emit");
    let radix_emitted = writer.finish();
    assert!(
        radix_emitted.contains("u32::from_str_radix(") && radix_emitted.contains(") as i64"),
        "{radix_emitted}"
    );
    let radix_body = radix_emitted.replace("l_raw", "raw");
    functions.push_str(&format!(
        "fn f{fn_index}(raw: String) -> i64 {{ match 'fac_result: {{ Ok::<i64, String>({radix_body}) }} {{ Ok(v) => v, Err(_) => -1 }} }}\n"
    ));
    functions.push_str(&format!(
        "fn check_{fn_index}() {{ assert_eq!(f{fn_index}(\"ff\".into()), 255_i64); assert_eq!(f{fn_index}(\"100000000\".into()), -1_i64); }}\n"
    ));
    fn_index += 1;

    let zero = HirExpression {
        id: HirId(22),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(u32_ty),
        span,
    };
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_conversion_expr_with_emitter(
        &mut emitter,
        &raw_source,
        &HirConversionTarget::Type(u32_ty),
        &[],
        Some(&zero),
        Some(signed),
    )
    .expect("widened recovery parse should emit");
    let recovery_emitted = writer.finish();
    assert!(
        recovery_emitted.contains(".parse::<u32>()") && recovery_emitted.contains(") as i64"),
        "{recovery_emitted}"
    );

    // 4. Non-assignable u64 -> i64 does not emit a lossy cast.
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_conversion_expr_with_emitter(
        &mut emitter,
        &raw_source,
        &HirConversionTarget::Type(u64_ty),
        &[],
        Some(&zero),
        Some(signed),
    )
    .expect("u64 parse should emit");
    let u64_emitted = writer.finish();
    assert!(!u64_emitted.contains(") as i64"), "{u64_emitted}");

    let calls = (0..fn_index)
        .map(|i| format!("check_{i}();"))
        .collect::<Vec<_>>()
        .join(" ");
    let dir = std::env::temp_dir().join(format!("faber-parse-widen-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("probe.rs");
    let binary = dir.join("probe");
    std::fs::write(&source, format!("{functions}\nfn main() {{ {calls} }}\n")).unwrap();
    let compile = std::process::Command::new("rustc")
        .args(["--edition=2024", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "{}\n{functions}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = std::process::Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    std::fs::remove_dir_all(dir).unwrap();
}
