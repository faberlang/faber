use super::*;
use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

fn test_codegen(table: &TypeTable) -> SwiftCodegen<'_> {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    SwiftCodegen::new(
        // Leak a box to get a static reference. This is safe in tests
        // because the program lives for the test duration.
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    )
}

/// Pre-intern names, then create a codegen sharing the same interner and
/// carrying the caller-populated table (ARCH-U5: intern before construction).
fn codegen_with_names<'a>(
    names: &[&str],
    types: &'a TypeTable,
) -> (SwiftCodegen<'a>, Vec<radix_lexer::Symbol>) {
    let mut interner = Interner::new();
    let syms: Vec<_> = names.iter().map(|n| interner.intern(n)).collect();
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    (codegen, syms)
}

fn int_expr(v: u64) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(v)),
        ty: None,
        span: Span::new(0, 0),
    }
}

#[test]
fn or_pattern_emits_comma_joined_case_label() {
    let types = TypeTable::new();
    let codegen = test_codegen(&types);
    let arm = HirMatchArm {
        patterns: vec![HirPattern::Or(vec![
            HirPattern::Literal(HirLiteral::Int(1)),
            HirPattern::Literal(HirLiteral::Int(2)),
        ])],
        body: int_expr(7),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();

    generate_discerne_expr(
        &codegen,
        &[int_expr(1)],
        std::slice::from_ref(&arm),
        &mut writer,
    )
    .expect("or-pattern alternatives emit in one Swift case label");
    assert!(writer.finish().contains("case 1, 2:"));
}

#[test]
fn nested_or_alternatives_flatten_in_case_labels() {
    let types = TypeTable::new();
    let codegen = test_codegen(&types);
    let arm = HirMatchArm {
        patterns: vec![HirPattern::Or(vec![
            HirPattern::Literal(HirLiteral::Int(1)),
            HirPattern::Or(vec![
                HirPattern::Literal(HirLiteral::Int(2)),
                HirPattern::Literal(HirLiteral::Int(3)),
            ]),
        ])],
        body: int_expr(7),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();

    generate_discerne_expr(
        &codegen,
        &[int_expr(1)],
        std::slice::from_ref(&arm),
        &mut writer,
    )
    .expect("nested or-pattern alternatives flatten into one case label");
    assert!(writer.finish().contains("case 1, 2, 3:"));
}

#[test]
fn tuple_column_or_pattern_expands_cartesian_case_labels() {
    let types = TypeTable::new();
    let codegen = test_codegen(&types);
    let arm = HirMatchArm {
        patterns: vec![
            HirPattern::Or(vec![
                HirPattern::Literal(HirLiteral::Int(1)),
                HirPattern::Literal(HirLiteral::Int(2)),
            ]),
            HirPattern::Literal(HirLiteral::Int(3)),
        ],
        body: int_expr(7),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();

    generate_discerne_expr(
        &codegen,
        &[int_expr(1), int_expr(2)],
        std::slice::from_ref(&arm),
        &mut writer,
    )
    .expect("tuple-column alternatives expand into case labels");
    assert!(writer.finish().contains("case (1, 3), (2, 3):"));
}

#[test]
fn variant_or_pattern_emits_shared_payload_binding() {
    let mut types = TypeTable::new();
    let payload_ty = types.primitive(Primitive::Int);
    let enum_ty = types.intern(radix_types::Type::Enum(DefId(10)));
    let mut interner = Interner::new();
    let choice_name = interner.intern("Choice");
    let first_name = interner.intern("First");
    let second_name = interner.intern("Second");
    let field_name = interner.intern("data");
    let other_field_name = interner.intern("other");
    let binding_name = interner.intern("payload");
    let field = || radix_hir::HirVariantField {
        name: field_name,
        ty: payload_ty,
        span: Span::new(0, 0),
    };
    let other_field = || radix_hir::HirVariantField {
        name: other_field_name,
        ty: payload_ty,
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(10),
            def_id: DefId(10),
            annotations: vec![],
            kind: radix_hir::HirItemKind::Enum(radix_hir::HirEnum {
                name: choice_name,
                type_params: vec![],
                commune_fields: vec![],
                variants: vec![
                    radix_hir::HirVariant {
                        def_id: DefId(11),
                        name: first_name,
                        fields: vec![field(), other_field()],
                        span: Span::new(0, 0),
                    },
                    radix_hir::HirVariant {
                        def_id: DefId(12),
                        name: second_name,
                        fields: vec![field(), other_field()],
                        span: Span::new(0, 0),
                    },
                ],
            }),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        &types,
        Box::leak(Box::new(interner)),
    );
    let binding = || HirPattern::Binding(DefId(20), binding_name);
    let arm = HirMatchArm {
        patterns: vec![HirPattern::Or(vec![
            HirPattern::Variant(DefId(11), vec![binding(), HirPattern::Wildcard]),
            HirPattern::Variant(DefId(12), vec![binding(), HirPattern::Wildcard]),
        ])],
        body: int_expr(7),
        span: Span::new(0, 0),
    };
    let subject = HirExpression {
        ty: Some(enum_ty),
        ..int_expr(1)
    };
    let mut writer = CodeWriter::new();

    generate_discerne_expr(
        &codegen,
        &[subject],
        std::slice::from_ref(&arm),
        &mut writer,
    )
    .expect("variant or-pattern alternatives share their payload binding");
    assert!(
        writer
            .finish()
            .contains("case .First(let l_payload, _), .Second(let l_payload, _):")
    );
}

fn issue(error: &radix_codegen_shared::CodegenError) -> &str {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .expect("named issue argument")
        .value
        .as_str()
}

#[test]
fn nested_or_pattern_keeps_the_named_swift_refusal() {
    let types = TypeTable::new();
    let (codegen, syms) = codegen_with_names(&["binding"], &types);
    let pattern = HirPattern::Alias(
        DefId(30),
        syms[0],
        Box::new(HirPattern::Or(vec![
            HirPattern::Literal(HirLiteral::Int(1)),
            HirPattern::Literal(HirLiteral::Int(2)),
        ])),
    );
    let mut writer = CodeWriter::new();

    let error = write_pattern(&codegen, &pattern, &mut writer)
        .expect_err("an or-pattern in an alias's nested position remains unsupported");
    assert_eq!(issue(&error), "swift_or_pattern_nested_unsupported_not_yet");
}

#[test]
fn bigint_switch_pattern_emits_the_magnus_literal() {
    let types = TypeTable::new();
    let codegen = test_codegen(&types);
    let mut writer = CodeWriter::new();
    write_literal_pattern(
        &codegen,
        &HirLiteral::BigInt("18446744073709551616".into()),
        &mut writer,
    )
    .expect("a big integer switch pattern is a Magnus value pattern");
    assert_eq!(writer.finish(), "faberMBig(\"18446744073709551616\")");
}

#[test]
fn regex_switch_pattern_refusal_names_kind_and_issue() {
    let types = TypeTable::new();
    let (codegen, syms) = codegen_with_names(&["a"], &types);
    let mut writer = CodeWriter::new();
    let error = write_literal_pattern(&codegen, &HirLiteral::Regex(syms[0], None), &mut writer)
        .expect_err("regex switch patterns have no Swift pattern spelling");
    assert_eq!(
        issue(&error),
        "swift_switch_literal_pattern_unsupported_not_yet"
    );
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "kind")
            .map(|arg| arg.value.as_str()),
        Some("Regex")
    );
}

#[test]
fn json_valor_switch_pattern_refusal_names_kind_and_issue() {
    let types = TypeTable::new();
    let codegen = test_codegen(&types);
    let mut writer = CodeWriter::new();
    let error = write_literal_pattern(
        &codegen,
        &HirLiteral::JsonValue(radix_syntax::JsonValue::Null),
        &mut writer,
    )
    .expect_err("JSON switch patterns have no Swift pattern spelling");
    assert_eq!(
        issue(&error),
        "swift_switch_literal_pattern_unsupported_not_yet"
    );
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "kind")
            .map(|arg| arg.value.as_str()),
        Some("JsonValor")
    );
}

// ── Conversio error policy ──────────────────────────────────────────

/// Pre-intern payloads, then create a codegen that shares the same interner
/// and carries the caller-populated table (ARCH-U5: finish interning into
/// the table BEFORE constructing the codegen over it).
fn setup_with_syms<'a>(
    names: &[&str],
    types: &'a TypeTable,
) -> (SwiftCodegen<'a>, Vec<radix_lexer::Symbol>) {
    let mut interner = Interner::new();
    let syms: Vec<_> = names.iter().map(|n| interner.intern(n)).collect();
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(HirModule {
            items: vec![],
            entry: None,
            entry_annotations: vec![],
            entry_args_name: None,
            entry_is_async: false,
        })),
        types,
        Box::leak(Box::new(interner)),
    );
    (codegen, syms)
}

fn typed_expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 0),
    }
}

/// The `list<b16>` text row stays refused by name; only the `list<b8>`
/// pair is the emitted `bytes` UTF-8 conversion (6a13d711).
#[test]
fn list_b16_to_textus_is_rejected_by_name() {
    let mut types = radix_types::TypeTable::new();
    let b16 = types.bits(radix_types::BitsWidth::B16);
    let list = types.array(b16);
    let text = types.primitive(radix_types::Primitive::String);
    let (codegen, _syms) = codegen_with_names(&[], &types);
    let source = typed_expr(
        1,
        HirExpressionKind::Literal(HirLiteral::Int(0)),
        Some(list),
    );
    let mut writer = CodeWriter::new();
    let error = generate_conversio_expr(
        &codegen,
        &source,
        &radix_hir::HirConversionTarget::Type(text),
        &[],
        None,
        &mut writer,
    )
    .expect_err("a b16 text conversion has no Swift arm");
    assert!(
        error.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "bits_conversion_unsupported_on_target_not_yet"),
        "expected the named list-decode refusal, got: {error:?}"
    );
}

/// Emit `source ↦ regex` outside `main`, every handler and every `⇥` function
/// (no frame can carry the failure), or inside a `⇥` function when `failable`
/// is set.
fn emit_regex_conversio(
    source_ty_prim: radix_types::Primitive,
    failable: bool,
) -> Result<String, radix_codegen_shared::CodegenError> {
    let types: &'static TypeTable = Box::leak(Box::new(TypeTable::new()));
    let (codegen, syms) = setup_with_syms(&["61"], types);
    if failable {
        codegen.replace_in_failable_fn(true);
    }
    let regex_id = types.primitive(radix_types::Primitive::Regex);
    let source_id = types.primitive(source_ty_prim);
    let kind = if source_ty_prim == radix_types::Primitive::Ascii {
        HirExpressionKind::Literal(HirLiteral::Ascii(syms[0]))
    } else {
        HirExpressionKind::Literal(HirLiteral::String(syms[0]))
    };
    let source = typed_expr(1, kind, Some(source_id));
    let mut writer = CodeWriter::new();
    generate_conversio_expr(
        &codegen,
        &source,
        &radix_hir::HirConversionTarget::Type(regex_id),
        &[],
        None,
        &mut writer,
    )?;
    Ok(writer.finish())
}

/// In a `⇥` function the failure propagates through the frame's `throws` (the
/// runtime throws `FaberRuntimeError.error(...)`, which a textus catch
/// unwraps): the conversion emits `try `, never the aborting `try!`.
#[test]
fn regex_conversio_in_a_failable_fn_emits_try() {
    let output = emit_regex_conversio(radix_types::Primitive::String, true)
        .expect("a failable function carries the failure");
    assert!(output.contains("try "), "{output}");
    assert!(!output.contains("try!"), "{output}");
}

/// Outside `main`, every handler and every `⇥` function no frame can carry
/// the failure: a named rejection.
#[test]
fn regex_conversio_outside_any_frame_is_rejected_by_name() {
    let error = emit_regex_conversio(radix_types::Primitive::String, false)
        .expect_err("no frame carries the failure");
    assert!(
        error.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "swift_regex_conversion_propagation_unsupported_not_yet"),
        "{error:?}"
    );
}

// ── lista ↦ tensor conversio: shape holes ───────────────────────────

/// A flat lista source under the target `[2, n]`: numeric literals with
/// `lista<f32>` type, one element per cell.
fn flat_lista_source(f32_ty: radix_types::TypeId, array_ty: radix_types::TypeId) -> HirExpression {
    let cell = |value: f64| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![
            radix_hir::HirArrayElement::Expr(cell(1.0)),
            radix_hir::HirArrayElement::Expr(cell(2.0)),
            radix_hir::HirArrayElement::Expr(cell(3.0)),
            radix_hir::HirArrayElement::Expr(cell(4.0)),
        ]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    }
}

/// Emit `flat ↦ tensor<f32, dims>` and return the Swift text.
fn emit_lista_tensor_conversio(
    dims: Vec<radix_types::IndexExpr>,
) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(radix_types::Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let array_ty = types.intern(radix_types::Type::Array(f32_ty));
    let dims: Vec<radix_types::IndexId> = dims
        .into_iter()
        .map(|dim| types.intern_index(dim))
        .collect();
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(dims));
    let target = types.tensor_with_shape(f32_ty, shape);
    let source = flat_lista_source(f32_ty, array_ty);
    let (codegen, _syms) = codegen_with_names(&[], &types);
    let mut writer = CodeWriter::new();
    generate_conversio_expr(
        &codegen,
        &source,
        &radix_hir::HirConversionTarget::Type(target),
        &[],
        None,
        &mut writer,
    )?;
    Ok(writer.finish())
}

/// Exactly one inferable target extent rides the holed route: the runtime
/// pins the hole from the flat count.
#[test]
fn lista_tensor_conversio_with_one_hole_emits_holed_fromlist() {
    let hole = radix_types::IndexExpr::Infer(radix_types::IndexVar(0));
    let two = radix_types::IndexExpr::Literal(2);
    let swift = emit_lista_tensor_conversio(vec![two, hole]).expect("one holed extent emits");
    assert!(swift.contains(".fromList(data: "), "got: {swift}");
    assert!(swift.contains(", holedShape: [2, nil])"), "got: {swift}");
    assert!(!swift.contains(", shape: "), "got: {swift}");
}

/// Two or more holes are underdetermined however many elements arrive: the
/// conversion refuses by name.
#[test]
fn lista_tensor_conversio_refuses_multi_hole_targets_by_name() {
    let error = emit_lista_tensor_conversio(vec![
        radix_types::IndexExpr::Infer(radix_types::IndexVar(0)),
        radix_types::IndexExpr::Infer(radix_types::IndexVar(1)),
    ])
    .expect_err("two holes must refuse");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "swift_type_unsupported_not_yet"),
        "{error:?}"
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "kind" && arg.value == "Tensor"),
        "{error:?}"
    );
}

/// A fully known shape leaves the emit unchanged: the plain `shape:`
/// argument, no holed route.
#[test]
fn lista_tensor_conversio_with_known_shape_keeps_the_plain_fromlist() {
    let swift = emit_lista_tensor_conversio(vec![
        radix_types::IndexExpr::Literal(2),
        radix_types::IndexExpr::Literal(2),
    ])
    .expect("a known shape emits");
    assert!(swift.contains(".fromList(data: "), "got: {swift}");
    assert!(swift.contains(", shape: [2, 2])"), "got: {swift}");
    assert!(!swift.contains("holedShape"), "got: {swift}");
}

/// A runtime `lista` value under a rank-one target rides the checked
/// `fromList` conversion, never the direct initializer: a count mismatch
/// must report through the declared error channel instead of trapping.
#[test]
fn lista_tensor_conversio_from_a_runtime_value_keeps_the_checked_fromlist() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(radix_types::Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let array_ty = types.intern(radix_types::Type::Array(f32_ty));
    let four = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![four]));
    let target = types.tensor_with_shape(f32_ty, shape);
    let mut interner = Interner::new();
    let plana = interner.intern("plana");
    let locals = vec![HirStatement {
        id: HirId(7),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(7),
            name: plana,
            ty: Some(array_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 0),
    }];
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(radix_hir::HirBlock::simple(locals, None, Span::new(0, 0))),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(hir, &types, Box::leak(Box::new(interner)));
    let source = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Path(DefId(7)),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_conversio_expr(
        &codegen,
        &source,
        &radix_hir::HirConversionTarget::Type(target),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let swift = writer.finish();
    assert!(swift.contains(".fromList(data: "), "got: {swift}");
    assert!(swift.contains(", shape: [4])"), "got: {swift}");
    assert!(!swift.contains("FaberTensor<Float>(data:"), "got: {swift}");
}

/// A static literal list under a rank-one target keeps the direct
/// initializer: the authored count is the target's, so the emit stays
/// unchecked.
#[test]
fn lista_tensor_conversio_from_a_static_literal_keeps_the_direct_initializer() {
    let swift = emit_lista_tensor_conversio(vec![radix_types::IndexExpr::Literal(4)])
        .expect("a static literal source emits the direct initializer");
    assert!(swift.contains("FaberTensor<Float>(data:"), "got: {swift}");
    assert!(!swift.contains(".fromList(data: "), "got: {swift}");
}

/// A `tabula` iteration whose body bracket-stores into that same map (need
/// b5ecd2a4, ruling O1(3)).
fn map_loop_out(store_target: u32) -> String {
    let mut types = radix_types::TypeTable::new();
    let text = types.intern(radix_types::Type::Primitive(Primitive::String));
    let int = types.intern(radix_types::Type::Primitive(Primitive::Int));
    let map = types.map(text, int);
    let path = |def: u32| HirExpression {
        id: HirId(def),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(map),
        span: Span::new(0, 0),
    };
    let store = HirExpression {
        id: HirId(50),
        kind: HirExpressionKind::Assign(
            Box::new(HirExpression {
                id: HirId(51),
                kind: HirExpressionKind::Index(Box::new(path(store_target)), Box::new(int_expr(1))),
                ty: Some(int),
                span: Span::new(0, 0),
            }),
            Box::new(int_expr(2)),
        ),
        ty: None,
        span: Span::new(0, 0),
    };
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(52),
            kind: HirStatementKind::Expr(store),
            span: Span::new(0, 0),
        }],
        None,
        Span::new(0, 0),
    );
    let mut interner = Interner::new();
    let key = interner.intern("k");
    let locals = [(1, "m"), (2, "other")]
        .iter()
        .map(|(def, name)| HirStatement {
            id: HirId(*def),
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id: DefId(*def),
                name: interner.intern(name),
                ty: Some(map),
                init: None,
                mutable: true,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: Span::new(0, 0),
        })
        .collect();
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(locals, None, Span::new(0, 0))),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(hir, &types, Box::leak(Box::new(interner)));
    let mut writer = CodeWriter::new();
    generate_for_expr(
        &codegen,
        radix_hir::HirForMode::Ref,
        &[],
        false,
        DefId(0),
        key,
        None,
        false,
        &path(1),
        &body,
        &mut writer,
    )
    .unwrap();
    writer.finish()
}

#[test]
fn map_loop_with_same_map_store_checks_size_each_step() {
    let out = map_loop_out(1);
    assert!(out.starts_with("do {\n"), "{out:?}");
    assert!(out.contains("let _fabmapsize = "), "{out:?}");
    assert_eq!(
        out.matches(
            ".count != _fabmapsize { faberFail(\"map changed size during iteration\", 70) }"
        )
        .count(),
        2,
        "{out:?}"
    );
    // The head check opens the body; the after-loop check closes it.
    let head = out.find("in ").unwrap();
    let first_check = out.find(".count != _fabmapsize").unwrap();
    let store = out.find("] = 2").unwrap();
    let last_check = out.rfind(".count != _fabmapsize").unwrap();
    assert!(
        head < first_check && first_check < store && store < last_check,
        "{out:?}"
    );
}

#[test]
fn map_loop_with_other_map_store_has_no_size_check() {
    let out = map_loop_out(2);
    assert!(!out.contains("_fabmapsize"), "{out:?}");
    assert!(!out.contains("do {"), "{out:?}");
    assert!(out.contains("for l_k in "), "{out:?}");
}

/// An alias of a primitive (`typus M = string`) used as a catch binding type
/// unwraps the `FaberRuntimeError` payload exactly like the primitive itself:
/// the wrapper is chosen by the thrown carrier, not the alias name.
#[test]
fn alias_of_textus_error_channel_unwraps_the_runtime_payload() {
    let types: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let textus = types.primitive(Primitive::String);
    let aliased = types.intern(Type::Alias(DefId(1), textus));
    let (codegen, syms) = codegen_with_names(&["err", "oops"], types);
    codegen.has_primitive_throws.set(true);
    let cape = HirCatch {
        binding_def_id: DefId(2),
        binding_name: syms[0],
        binding_ty: Some(aliased),
        body: HirBlock::simple(vec![], None, Span::new(0, 0)),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape, &mut writer);
    let output = writer.finish();
    assert!(
        output.contains("FaberRuntimeError.message(from: error)"),
        "{output:?}"
    );
}

/// A primitive error channel keeps unwrapping when it is not aliased.
#[test]
fn plain_textus_error_channel_unwraps_the_runtime_payload() {
    let types: &'static TypeTable = Box::leak(Box::new(TypeTable::new()));
    let textus = types.primitive(Primitive::String);
    let (codegen, syms) = codegen_with_names(&["err", "oops"], types);
    codegen.has_primitive_throws.set(true);
    let cape = HirCatch {
        binding_def_id: DefId(2),
        binding_name: syms[0],
        binding_ty: Some(textus),
        body: HirBlock::simple(vec![], None, Span::new(0, 0)),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape, &mut writer);
    let output = writer.finish();
    assert!(
        output.contains("FaberRuntimeError.message(from: error)"),
        "{output:?}"
    );
}

/// Typed non-text primitives (e.g. `int`, `bool`) wrap at `throw` via
/// `FaberRuntimeError.value(...)` and unwrap via `FaberRuntimeError.unwrap(error, as: T.self)`.
#[test]
fn typed_non_text_primitive_error_channel_wraps_and_unwraps_typed_payload() {
    let types: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let numerus = types.primitive(Primitive::Int);
    let bivalens = types.primitive(Primitive::Bool);
    let list_int = types.array(numerus);
    let u8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let (codegen, syms) = codegen_with_names(&["err", "oops"], types);
    codegen.has_primitive_throws.set(true);

    let throw_int = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(HirLiteral::Int(42)),
            ty: Some(numerus),
            span: Span::new(0, 0),
        })),
        ty: None,
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &throw_int, &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "throw FaberRuntimeError.value((42 as Int))"
    );

    let throw_empty_list = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(5),
            kind: HirExpressionKind::Array(vec![]),
            ty: Some(list_int),
            span: Span::new(0, 0),
        })),
        ty: None,
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &throw_empty_list, &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "throw FaberRuntimeError.value(([] as [Int]))"
    );

    let throw_u8 = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(7),
            kind: HirExpressionKind::Literal(HirLiteral::Int(42)),
            ty: Some(u8_ty),
            span: Span::new(0, 0),
        })),
        ty: None,
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &throw_u8, &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "throw FaberRuntimeError.value((42 as UInt8))"
    );

    let throw_i32 = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(9),
            kind: HirExpressionKind::Literal(HirLiteral::Int(42)),
            ty: Some(i32_ty),
            span: Span::new(0, 0),
        })),
        ty: None,
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &throw_i32, &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "throw FaberRuntimeError.value((42 as Int32))"
    );

    let use_def = |id: u32, def_id: DefId, ty: TypeId| {
        HirBlock::simple(
            vec![],
            Some(Box::new(HirExpression {
                id: HirId(id),
                kind: HirExpressionKind::Path(def_id),
                ty: Some(ty),
                span: Span::new(0, 0),
            })),
            Span::new(0, 0),
        )
    };

    let cape_u8 = HirCatch {
        binding_def_id: DefId(4),
        binding_name: syms[0],
        binding_ty: Some(u8_ty),
        body: use_def(90, DefId(4), u8_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape_u8, &mut writer);
    assert_eq!(
        writer.finish(),
        "let l_err = FaberRuntimeError.unwrap(error, as: UInt8.self)"
    );

    let cape_int = HirCatch {
        binding_def_id: DefId(2),
        binding_name: syms[0],
        binding_ty: Some(numerus),
        body: use_def(91, DefId(2), numerus),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape_int, &mut writer);
    assert_eq!(
        writer.finish(),
        "let l_err = FaberRuntimeError.unwrap(error, as: Int.self)"
    );

    let cape_bool = HirCatch {
        binding_def_id: DefId(3),
        binding_name: syms[0],
        binding_ty: Some(bivalens),
        body: use_def(92, DefId(3), bivalens),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape_bool, &mut writer);
    assert_eq!(
        writer.finish(),
        "let l_err = FaberRuntimeError.unwrap(error, as: Bool.self)"
    );

    // An unused catch binding discards via `_ = ...` instead of triggering an unused-value warning.
    let cape_unused = HirCatch {
        binding_def_id: DefId(6),
        binding_name: syms[0],
        binding_ty: Some(numerus),
        body: HirBlock::simple(vec![], None, Span::new(0, 0)),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape_unused, &mut writer);
    assert_eq!(
        writer.finish(),
        "_ = FaberRuntimeError.unwrap(error, as: Int.self)"
    );
}

/// A throw emits its own typed payload directly, so a local catch for the
/// member type unwraps directly while a union catch reconstructs the union
/// carrier via `FaberRuntimeError.tryUnwrap`.
#[test]
fn union_error_channel_preserves_member_throw_and_reconstructs_at_catch() {
    let types: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let numerus = types.primitive(Primitive::Int);
    let textus = types.primitive(Primitive::String);
    let union_ty = types.intern(radix_types::Type::Union(vec![numerus, textus]));
    let (codegen, syms) = codegen_with_names(&["err", "oops"], types);
    codegen.has_primitive_throws.set(true);

    let carrier = codegen
        .union_carrier_name_for(&[numerus, textus])
        .expect("union carrier name");

    let throw_int = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
            ty: Some(numerus),
            span: Span::new(0, 0),
        })),
        ty: None,
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &throw_int, &mut writer).unwrap();
    assert_eq!(writer.finish(), "throw FaberRuntimeError.value((7 as Int))");

    let text_sym = syms[1];
    let throw_text = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Literal(HirLiteral::String(text_sym)),
            ty: Some(textus),
            span: Span::new(0, 0),
        })),
        ty: None,
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &throw_text, &mut writer).unwrap();
    assert_eq!(writer.finish(), "throw FaberRuntimeError.error(\"oops\")");

    // Local catch for the member type unwraps directly as Int.
    let cape_member = HirCatch {
        binding_def_id: DefId(4),
        binding_name: syms[0],
        binding_ty: Some(numerus),
        body: HirBlock::simple(
            vec![],
            Some(Box::new(HirExpression {
                id: HirId(93),
                kind: HirExpressionKind::Path(DefId(4)),
                ty: Some(numerus),
                span: Span::new(0, 0),
            })),
            Span::new(0, 0),
        ),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape_member, &mut writer);
    assert_eq!(
        writer.finish(),
        "let l_err = FaberRuntimeError.unwrap(error, as: Int.self)"
    );

    // Caller catch for the union reconstructs the union carrier from either
    // the union or any member error payload.
    let cape_union = HirCatch {
        binding_def_id: DefId(5),
        binding_name: syms[0],
        binding_ty: Some(union_ty),
        body: HirBlock::simple(
            vec![],
            Some(Box::new(HirExpression {
                id: HirId(94),
                kind: HirExpressionKind::Path(DefId(5)),
                ty: Some(union_ty),
                span: Span::new(0, 0),
            })),
            Span::new(0, 0),
        ),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_catch_binding(&codegen, &cape_union, &mut writer);
    let catch_out = writer.finish();
    assert!(
        catch_out.contains(&format!(
            "FaberRuntimeError.tryUnwrap(error, as: {carrier}.self)"
        )),
        "{catch_out}"
    );
    assert!(
        catch_out.contains("FaberRuntimeError.tryUnwrap(error, as: Int.self)"),
        "{catch_out}"
    );
    assert!(
        catch_out.contains("FaberRuntimeError.tryUnwrap(error, as: String.self)"),
        "{catch_out}"
    );
}

/// An `inf` range bound or binder walks as a `Magnus` while-loop: the Go
/// `*big.Int` counted loop's shape, not a `stride` over a bounded carrier.
fn inf_range_loop_out(
    kind: HirRangeKind,
    implied: bool,
    end_value: i64,
    step: Option<u64>,
    bounded_binder: bool,
) -> Result<String, radix_codegen_shared::CodegenError> {
    let types: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let binding_ty = Some(if bounded_binder {
        types.sized_numeric(Primitive::Int, NumericWidth::I64)
    } else {
        inf
    });
    let (codegen, syms) = codegen_with_names(&["i"], types);
    let bound = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(inf),
        span: Span::new(0, 0),
    };
    let end = if end_value < 0 {
        HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Unary(
                radix_hir::HirUnOp::Neg,
                Box::new(bound(2, (-end_value) as u64)),
            ),
            ty: Some(inf),
            span: Span::new(0, 0),
        }
    } else {
        bound(2, end_value as u64)
    };
    let step = step.map(|value| bound(3, value));
    let iter = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Range {
            start: Box::new(bound(1, 0)),
            end: Box::new(end),
            step: step.map(Box::new),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind,
            descending: false,
            implied_start: implied,
        },
        ty: Some(inf),
        span: Span::new(0, 0),
    };
    let body = HirBlock::simple(vec![], None, Span::new(0, 0));
    let mut writer = CodeWriter::new();
    let result = generate_for_expr(
        &codegen,
        radix_hir::HirForMode::Range,
        &[],
        false,
        DefId(0),
        syms[0],
        binding_ty,
        false,
        &iter,
        &body,
        &mut writer,
    );
    result.map(|()| writer.finish())
}

#[test]
fn exclusive_inf_range_walks_as_a_magnus_while_loop() {
    let out = inf_range_loop_out(HirRangeKind::Exclusive, false, 9, None, false)
        .expect("an exclusive inf range lowers");
    assert!(out.starts_with("do {\n"), "{out:?}");
    assert!(out.contains("let _faberFrom = Magnus(Int64(0))"), "{out:?}");
    assert!(out.contains("let _faberTo = Magnus(Int64(9))"), "{out:?}");
    assert!(out.contains("let _faberStep = Magnus(Int64(1))"), "{out:?}");
    assert!(
        out.contains(
            "if _faberStep <= Magnus.zero() { faberFail(\"range step must be positive\", 70) }"
        ),
        "{out:?}"
    );
    assert!(out.contains("while _faberCursor < _faberTo {"), "{out:?}");
    assert!(out.contains("let l_i = _faberCursor"), "{out:?}");
    assert!(!out.contains("stride(from:"), "{out:?}");
}

#[test]
fn inclusive_stepped_inf_range_tests_both_ends_inclusively() {
    let out = inf_range_loop_out(HirRangeKind::Inclusive, false, 9, Some(3), false)
        .expect("a stepped inclusive inf range lowers");
    assert!(out.contains("let _faberStep = Magnus(Int64(3))"), "{out:?}");
    assert!(out.contains("while _faberCursor <= _faberTo {"), "{out:?}");
}

#[test]
fn inf_range_stride_follows_the_head_and_perge_still_steps() {
    let out = inf_range_loop_out(HirRangeKind::Exclusive, false, 9, None, false)
        .expect("an inf range lowers");
    assert!(out.contains("let _faberAdvance = _faberStep"), "{out:?}");
    // The cursor advances through a `defer`, so a `perge` in the body still
    // takes the step instead of repeating the same value forever.
    let defer = out.find("defer { _faberCursor = _faberCursor + _faberAdvance }");
    let binder = out.find("let l_i = _faberCursor");
    assert!(
        matches!((defer, binder), (Some(d), Some(b)) if d < b),
        "{out:?}"
    );
}

/// A bounded binder cannot hold an `inf` cursor: the neighbouring case names
/// itself instead of emitting Swift that would not compile.
#[test]
fn implied_inf_range_never_selects_a_descending_walk() {
    let out = inf_range_loop_out(HirRangeKind::Inclusive, true, 9, Some(3), false)
        .expect("an implied inf range lowers");
    assert!(out.contains("var _faberCursor = _faberFrom"), "{out:?}");
    assert!(out.contains("let _faberAdvance = _faberStep"), "{out:?}");
    assert!(out.contains("while _faberCursor <= _faberTo {"), "{out:?}");
    assert!(!out.contains("_faberFrom > _faberTo"), "{out:?}");
    assert!(!out.contains("_faberStep : -_faberStep"), "{out:?}");
}

#[test]
fn inf_range_with_a_bounded_binder_is_refused_by_name() {
    let err = inf_range_loop_out(HirRangeKind::Exclusive, false, 9, None, true)
        .expect_err("a bounded binder over an inf bound is refused");
    let arg = |name: &str| {
        err.args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str())
    };
    assert_eq!(arg("issue"), Some("inf_target_unsupported_not_yet"));
    assert_eq!(
        arg("construct"),
        Some("a counted range with an `inf` bound and a bounded loop variable")
    );
}

#[test]
fn swift_ranges_obey_explicit_direction_and_endpoints() {
    let types = TypeTable::new();
    let codegen = test_codegen(&types);
    let emit = |a, b, kind, descending| {
        let mut writer = CodeWriter::new();
        write_swift_range(
            &codegen,
            &int_expr(a),
            &int_expr(b),
            Some(&int_expr(2)),
            kind,
            descending,
            &mut writer,
        )
        .unwrap();
        let out = writer.finish();
        assert!(
            out.contains("faberStep <= 0") && out.contains("range step must be positive"),
            "{out}"
        );
        assert!(
            out.contains("addingReportingOverflow") && !out.contains("faberFrom > faberTo"),
            "{out}"
        );
        out
    };
    let inverted = emit(3, 0, HirRangeKind::Exclusive, false);
    assert!(inverted.contains("state.cursor >= Int128(faberTo)"));
    assert!(inverted.contains("addingReportingOverflow(faberStep)"));
    assert!(emit(0, 3, HirRangeKind::Inclusive, false).contains("state.cursor > Int128(faberTo)"));
    let reverse = emit(0, 3, HirRangeKind::Exclusive, true);
    assert!(reverse.contains("cursor: Int128(faberTo) - 1"));
    assert!(reverse.contains("state.cursor < Int128(faberFrom)"));
    assert!(reverse.contains("addingReportingOverflow(-faberStep)"));
    assert!(emit(0, 3, HirRangeKind::Inclusive, true).contains("cursor: Int128(faberTo),"));
}

/// A wholly bounded range keeps its `for … in` shape: the bounded binder
/// stays bounded.
#[test]
fn implied_negative_inf_range_pins_ascending_and_keeps_step_validation() {
    let out = inf_range_loop_out(HirRangeKind::Inclusive, true, -3, Some(2), false)
        .expect("an implied negative inf range lowers to an empty ascending walk");
    assert!(out.contains("var _faberCursor = _faberFrom"), "{out}");
    assert!(out.contains("_faberStep <= Magnus.zero()"), "{out}");
    assert!(out.contains("while _faberCursor <= _faberTo"), "{out}");
}

#[test]
fn bounded_range_keeps_the_for_in_walk() {
    let types: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let int = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let (codegen, syms) = codegen_with_names(&["i"], types);
    let bound = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(int),
        span: Span::new(0, 0),
    };
    let iter = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            start: Box::new(bound(1, 0)),
            end: Box::new(bound(2, 3)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            descending: false,
            implied_start: false,
        },
        ty: None,
        span: Span::new(0, 0),
    };
    let body = HirBlock::simple(vec![], None, Span::new(0, 0));
    let mut writer = CodeWriter::new();
    generate_for_expr(
        &codegen,
        radix_hir::HirForMode::Range,
        &[],
        false,
        DefId(0),
        syms[0],
        Some(int),
        false,
        &iter,
        &body,
        &mut writer,
    )
    .expect("a bounded range keeps the for-in walk");
    let out = writer.finish();
    assert!(out.contains("for l_i in 0..<3 "), "{out:?}");
    assert!(!out.contains("_faberCursor"), "{out:?}");
}

/// The `inf` narrowing emits the checked bignum helpers, not a Swift cast:
/// the value can exceed every bounded carrier before the check runs.
#[test]
fn inf_narrowing_conversion_and_store_emit_the_checked_helpers() {
    let types: &'static mut TypeTable = Box::leak(Box::new(TypeTable::new()));
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let (codegen, _) = codegen_with_names(&[], types);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(3)),
        ty: Some(inf),
        span: Span::new(0, 0),
    };
    let conversion = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source.clone()),
            target: radix_hir::HirConversionTarget::Type(i64_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(i64_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &conversion, &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "faberInfNarrow(Magnus(Int64(3)), Int64.self, \"i64\")"
    );

    let store = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source),
            target: radix_hir::HirConversionTarget::Type(u64_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(radix_hir::HirStoreSite {
                kind: radix_hir::HirStoreKind::Declaration,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            }),
        },
        ty: Some(u64_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &store, &mut writer).unwrap();
    let out = writer.finish();
    assert!(
        out.starts_with("faberInfStore(Magnus(Int64(3)), UInt64.self, \"u64\""),
        "{out:?}"
    );
}

#[test]
fn union_match_switches_over_each_associated_value_case() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let union = types.intern(radix_types::Type::Union(vec![number, text]));
    let codegen = test_codegen(&types);
    let mut subject = int_expr(1);
    subject.ty = Some(union);
    let arm = |ty| radix_hir::HirMatchArm {
        patterns: vec![radix_hir::HirPattern::TypeTest {
            ty,
            candidate: None,
            binding: None,
        }],
        body: int_expr(0),
        span: Span::new(0, 0),
    };
    let arms = [arm(number), arm(text)];
    let mut writer = CodeWriter::new();

    super::generate_discerne_expr(&codegen, &[subject], &arms, &mut writer)
        .expect("a closed union match lowers to its associated-value cases");
    let output = writer.finish();
    assert!(output.contains("case .numerus(_):"), "{output}");
    assert!(output.contains("case .textus(_):"), "{output}");
    assert!(
        !output.contains("default:"),
        "closed union match is exhaustive: {output}"
    );
}

#[test]
fn family_pattern_union_match_emits_case_and_narrows_path_scrutinee() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let record_ty = types.intern(radix_types::Type::Record(Default::default()));
    let union = types.intern(radix_types::Type::Union(vec![record_ty, number]));
    let (mut codegen, syms) = codegen_with_names(&["value", "r"], &types);
    let value_def = DefId(10);
    let r_def = DefId(11);
    codegen.names.register_def(value_def, syms[0]);
    let subject = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(value_def),
        ty: Some(union),
        span: Span::new(0, 0),
    };
    let arms = [
        radix_hir::HirMatchArm {
            patterns: vec![radix_hir::HirPattern::Family {
                family: radix_hir::HirPatternFamily::Record,
                binding: Some((r_def, syms[1])),
                resolved: Some(record_ty),
            }],
            body: HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Path(value_def),
                ty: Some(record_ty),
                span: Span::new(0, 0),
            },
            span: Span::new(0, 0),
        },
        radix_hir::HirMatchArm {
            patterns: vec![radix_hir::HirPattern::TypeTest {
                ty: number,
                candidate: None,
                binding: None,
            }],
            body: HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(value_def),
                ty: Some(number),
                span: Span::new(0, 0),
            },
            span: Span::new(0, 0),
        },
    ];
    let mut writer = CodeWriter::new();

    super::generate_discerne_expr(&codegen, &[subject], &arms, &mut writer)
        .expect("resolved family pattern lowers to its union carrier case");
    let output = writer.finish();
    let scrutinee_ident = codegen.resolve_def(value_def);
    assert!(output.contains("case let ."), "{output}");
    assert!(output.contains("(l_r):"), "{output}");
    assert!(
        output.contains(&format!("let {scrutinee_ident} = l_r")),
        "{output}"
    );
    assert!(
        output.contains(&format!("case let .numerus({scrutinee_ident}):")),
        "{output}"
    );
    assert!(
        !output.contains("default:"),
        "closed union match is exhaustive: {output}"
    );
}

#[test]
fn fallible_numeric_and_text_conversio_throws_inside_handler() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let text_ty = types.primitive(Primitive::String);
    let u8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let float_ty = types.primitive(Primitive::Float);
    let codegen = test_codegen(&types);
    codegen.handler_depth.set(1);

    let text_src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
        ty: Some(text_ty),
        span: Span::new(0, 0),
    };
    let mut w1 = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &text_src,
        &radix_hir::HirConversionTarget::Type(int_ty),
        &[],
        None,
        &mut w1,
    )
    .unwrap();
    let out1 = w1.finish();
    assert!(out1.starts_with("try ({"), "{out1}");
    assert!(
        out1.contains("throw FaberRuntimeError.error(\"text to integer conversion failed\")"),
        "{out1}"
    );

    let mut int_src = int_expr(300);
    int_src.ty = Some(int_ty);
    let mut w2 = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &int_src,
        &radix_hir::HirConversionTarget::Type(u8_ty),
        &[],
        None,
        &mut w2,
    )
    .unwrap();
    let out2 = w2.finish();
    assert!(out2.starts_with("try ({"), "{out2}");
    assert!(out2.contains("UInt8(exactly:"), "{out2}");
    assert!(out2.contains("throw FaberRuntimeError.error("), "{out2}");

    let float_src = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(1e300)),
        ty: Some(float_ty),
        span: Span::new(0, 0),
    };
    let mut w3 = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &float_src,
        &radix_hir::HirConversionTarget::Type(int_ty),
        &[],
        None,
        &mut w3,
    )
    .unwrap();
    let out3 = w3.finish();
    assert!(out3.starts_with("try ({"), "{out3}");
    assert!(out3.contains("throws -> Int in"), "{out3}");
    assert!(out3.contains("throw FaberRuntimeError.error("), "{out3}");
}

/// A narrowing integer `↦` outside a failable frame traps with the runner's
/// conversion fault (exit 65), never with Swift's native fixed-width
/// initializer abort.
#[test]
fn out_of_range_integer_narrowing_traps_with_the_conversion_fault() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let u16_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U16);
    let u8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let codegen = test_codegen(&types);

    for source_ty in [int_ty, u16_ty] {
        let mut source = int_expr(300);
        source.ty = Some(source_ty);
        let mut writer = CodeWriter::new();
        super::generate_conversio_expr(
            &codegen,
            &source,
            &radix_hir::HirConversionTarget::Type(u8_ty),
            &[],
            None,
            &mut writer,
        )
        .unwrap();
        let out = writer.finish();
        assert!(
            out.starts_with("({ guard let _fabconv = UInt8(exactly: "),
            "{out}"
        );
        assert!(
            out.contains("faberFail(\"integer conversion out of range\", 65)"),
            "{out}"
        );
        assert!(
            !out.contains("FaberRuntimeError"),
            "a non-failable frame traps instead of throwing: {out}"
        );
    }
    assert!(
        codegen.uses_trap_helpers.get(),
        "the guard needs the trap helper block"
    );
}

#[test]
fn int_to_instant_conversio_uses_epoch_seconds() {
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let instant_ty = types.primitive(Primitive::Instant);
    let codegen = test_codegen(&types);
    let mut src = int_expr(0);
    src.ty = Some(int_ty);
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &src,
        &radix_hir::HirConversionTarget::Type(instant_ty),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert_eq!(out, "Date(timeIntervalSince1970: Double(0))");
}

#[test]
fn text_to_instant_conversio_with_recovery_closes_guard_and_returns_parsed_value() {
    let types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let instant_ty = types.primitive(Primitive::Instant);
    let (codegen, syms) = codegen_with_names(&["not-a-datetime"], &types);
    let src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::String(syms[0])),
        ty: Some(text_ty),
        span: Span::new(0, 0),
    };
    let int_ty = types.primitive(Primitive::Int);
    let mut epoch_src = int_expr(0);
    epoch_src.ty = Some(int_ty);
    let recovery = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Conversion {
            source: Box::new(epoch_src),
            target: radix_hir::HirConversionTarget::Type(instant_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(instant_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &src,
        &radix_hir::HirConversionTarget::Type(instant_ty),
        &[],
        Some(&recovery),
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert_eq!(
        out,
        "({ guard let _fabins = faberInstansParse(\"not-a-datetime\") else { return Date(timeIntervalSince1970: Double(0)) }; return _fabins })()"
    );
}

#[test]
fn sized_instans_conversio_preserves_precision_and_narrows_to_seconds() {
    let mut types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let instant_ty = types.primitive(Primitive::Instant);
    let ms_ty = types.sized_instans(radix_types::instant_precision::InstansPrecision::Millis);
    let ns_ty = types.sized_instans(radix_types::instant_precision::InstansPrecision::Nanos);
    let (codegen, syms) = codegen_with_names(&["1979-05-27T07:32:00.123456Z"], &types);

    let text_src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::String(syms[0])),
        ty: Some(text_ty),
        span: Span::new(0, 0),
    };
    let mut w_parse = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &text_src,
        &radix_hir::HirConversionTarget::Type(ns_ty),
        &[],
        None,
        &mut w_parse,
    )
    .unwrap();
    let parse_out = w_parse.finish();
    assert!(
        parse_out.contains("faberSizedInstansParse(\"1979-05-27T07:32:00.123456Z\", 9)"),
        "{parse_out}"
    );

    let int_ty = types.primitive(Primitive::Int);
    let mut epoch_src = int_expr(0);
    epoch_src.ty = Some(int_ty);
    let sec_expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Conversion {
            source: Box::new(epoch_src.clone()),
            target: radix_hir::HirConversionTarget::Type(instant_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(instant_ty),
        span: Span::new(0, 0),
    };
    let mut w_widen = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &sec_expr,
        &radix_hir::HirConversionTarget::Type(ms_ty),
        &[],
        None,
        &mut w_widen,
    )
    .unwrap();
    let widen_out = w_widen.finish();
    assert!(
        widen_out.contains("FaberSizedInstans(sec: Int64(floor((")
            && widen_out.contains(").timeIntervalSince1970)), nsec: 0, digits: 3)"),
        "{widen_out}"
    );

    let float_ty = types.primitive(Primitive::Float);
    let float_src = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Literal(HirLiteral::Float(1.5)),
        ty: Some(float_ty),
        span: Span::new(0, 0),
    };
    let mut w_frac = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &float_src,
        &radix_hir::HirConversionTarget::Type(ms_ty),
        &[],
        None,
        &mut w_frac,
    )
    .unwrap();
    let frac_out = w_frac.finish();
    assert_eq!(
        frac_out,
        "FaberSizedInstans.fromEpochUnits(Double(1.5), 1_000, digits: 3)"
    );

    let ns_expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Conversion {
            source: Box::new(epoch_src),
            target: radix_hir::HirConversionTarget::Type(ns_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(ns_ty),
        span: Span::new(0, 0),
    };
    let mut w_narrow = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &ns_expr,
        &radix_hir::HirConversionTarget::Type(instant_ty),
        &[],
        None,
        &mut w_narrow,
    )
    .unwrap();
    let narrow_out = w_narrow.finish();
    assert!(
        narrow_out.contains("Date(timeIntervalSince1970: Double((")
            && narrow_out.contains(").wholeSeconds))"),
        "{narrow_out}"
    );

    let mut w_text = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &ns_expr,
        &radix_hir::HirConversionTarget::Type(text_ty),
        &[],
        None,
        &mut w_text,
    )
    .unwrap();
    let text_out = w_text.finish();
    assert!(
        text_out.starts_with("faberSizedInstansText(") && text_out.ends_with(", 9)"),
        "{text_out}"
    );

    let mut w_box = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &ns_expr,
        &radix_hir::HirConversionTarget::Type(types.primitive(Primitive::Value)),
        &[],
        None,
        &mut w_box,
    )
    .unwrap();
    let box_out = w_box.finish();
    assert!(box_out.starts_with("faberValorBox("), "{box_out}");
    assert!(crate::VALOR_HELPERS.contains("case let si as FaberSizedInstans: return .instans(si)"));
    assert!(crate::VALOR_HELPERS.contains("CustomStringConvertible"));
    assert!(crate::VALOR_HELPERS.contains("case .instans(let i): return i.description"));
    assert!(
        crate::VALOR_HELPERS
            .contains("static func fromIntegerUnits<T: BinaryInteger>(_ units: T, _ unitsPerSecond: Int64, digits: Int) -> FaberSizedInstans")
    );
    assert!(
        crate::VALOR_HELPERS
            .contains("static func fromEpochUnits(_ value: Double, _ unitsPerSec: Int64, digits: Int) -> FaberSizedInstans {\n        fromIntegerUnits(Int128(value), unitsPerSec, digits: digits)\n    }")
    );

    let valor_ty = types.primitive(Primitive::Value);
    let valor_src = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Literal(HirLiteral::String(syms[0])),
        ty: Some(valor_ty),
        span: Span::new(0, 0),
    };
    let mut w_unbox = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &valor_src,
        &radix_hir::HirConversionTarget::Type(ns_ty),
        &[],
        None,
        &mut w_unbox,
    )
    .unwrap();
    let unbox_out = w_unbox.finish();
    assert!(unbox_out.contains("faberValorSizedD9("), "{unbox_out}");
}

#[test]
fn bounded_list_to_tensor_conversio_pads_to_capacity() {
    let mut types = TypeTable::new();
    let float_ty = types.primitive(Primitive::Float);
    let cap = types.intern_index(radix_types::IndexExpr::Literal(8));
    let bounded_ty = types.intern(radix_types::Type::BoundedArray {
        element: float_ty,
        capacity: cap,
    });
    let tensor_ty = types.intern(radix_types::Type::Tensor(float_ty, cap));
    let codegen = test_codegen(&types);
    let src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(bounded_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &src,
        &radix_hir::HirConversionTarget::Type(tensor_ty),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(out.contains("let _fabpad: [Double] = "), "{out}");
    assert!(out.contains("let _fabfill: Double = 0.0"), "{out}");
    assert!(
        out.contains("Array(repeating: _fabfill, count: Swift.max(0, 8 - _fabpad.count))"),
        "{out}"
    );
    assert!(out.contains("shape: [8])"), "{out}");
}

/// `list<f32, size N>` pads as `[Float]`, not an untyped literal Swift infers as `[Double]`.
#[test]
fn bounded_list_f32_to_tensor_pads_with_float_element_type() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(radix_types::Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let cap = types.intern_index(radix_types::IndexExpr::Literal(2));
    let bounded_ty = types.intern(radix_types::Type::BoundedArray {
        element: f32_ty,
        capacity: cap,
    });
    let tensor_ty = types.intern(radix_types::Type::Tensor(f32_ty, cap));
    let cell = |value: f64| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };
    let src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![
            radix_hir::HirArrayElement::Expr(cell(1.0)),
            radix_hir::HirArrayElement::Expr(cell(3.0)),
        ]),
        ty: Some(bounded_ty),
        span: Span::new(0, 0),
    };
    let codegen = test_codegen(&types);
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &src,
        &radix_hir::HirConversionTarget::Type(tensor_ty),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(
        out.contains("let _fabpad: [Float] = "),
        "pad temporary must carry Float, got {out}"
    );
    assert!(out.contains("let _fabfill: Float = 0.0"), "{out}");
    assert!(out.contains("FaberTensor<Float>(data: _fabpad"), "{out}");
    assert!(!out.contains("let _fabpad = "), "{out}");
}

#[test]
fn tensor_u8_to_list_b8_uses_data_and_list_to_cursor_wraps_generator() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let b8_ty = types.intern(radix_types::Type::Bits(radix_types::BitsWidth::B8));
    let int_ty = types.primitive(Primitive::Int);
    let shape = types.intern_index(radix_types::IndexExpr::Literal(3));
    let tensor_u8_ty = types.intern(radix_types::Type::Tensor(u8_ty, shape));
    let list_b8_ty = types.intern(radix_types::Type::Array(b8_ty));
    let list_int_ty = types.intern(radix_types::Type::Array(int_ty));
    let cursor_int_ty = types.intern(radix_types::Type::Cursor(int_ty));
    let codegen = test_codegen(&types);

    let tensor_src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(tensor_u8_ty),
        span: Span::new(0, 0),
    };
    let mut w1 = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &tensor_src,
        &radix_hir::HirConversionTarget::Type(list_b8_ty),
        &[],
        None,
        &mut w1,
    )
    .unwrap();
    assert!(w1.finish().ends_with(".data"));

    let list_src = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(list_int_ty),
        span: Span::new(0, 0),
    };
    let mut w2 = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &list_src,
        &radix_hir::HirConversionTarget::Type(cursor_int_ty),
        &[],
        None,
        &mut w2,
    )
    .unwrap();
    let out2 = w2.finish();
    assert!(out2.contains("FaberSyncGenerator<Int>"), "{out2}");
}

/// `matrix<f32, [R, C]> ↦ list<f32>` is the carrier's row-major `.data`.
/// A non-square shape uses the same arm, so the emit is not a hardcoded 2×2
/// rebuild. An element mismatch declines by name instead of `as!`.
#[test]
fn matrix_to_list_materializes_flat_data_for_any_static_shape() {
    fn emit(rows: u64, cols: u64, target_is_f32: bool) -> Result<String, crate::CodegenError> {
        let mut types = TypeTable::new();
        let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
        let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
        let row = types.intern_index(radix_types::IndexExpr::Literal(rows));
        let col = types.intern_index(radix_types::IndexExpr::Literal(cols));
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![row, col]));
        let matrix_ty = types.intern(radix_types::Type::Matrix(f32_ty, shape));
        let list_ty = types.intern(radix_types::Type::Array(if target_is_f32 {
            f32_ty
        } else {
            i32_ty
        }));
        let codegen = test_codegen(&types);
        let src = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Array(Vec::new()),
            ty: Some(matrix_ty),
            span: Span::new(0, 0),
        };
        let mut writer = CodeWriter::new();
        super::generate_conversio_expr(
            &codegen,
            &src,
            &radix_hir::HirConversionTarget::Type(list_ty),
            &[],
            None,
            &mut writer,
        )?;
        Ok(writer.finish())
    }

    for (rows, cols) in [(2, 2), (2, 3)] {
        let out = emit(rows, cols, true).unwrap_or_else(|err| panic!("{rows}x{cols}: {err:?}"));
        assert!(
            out.ends_with(".data"),
            "{rows}x{cols} must materialize the flat carrier buffer, got {out}"
        );
        assert!(
            !out.contains("as!") && !out.contains("as?"),
            "{rows}x{cols} must not force-cast the matrix, got {out}"
        );
        assert!(
            !out.contains("[2, 2]") && !out.contains("rows:"),
            "{rows}x{cols} must not rebuild a shape, got {out}"
        );
    }

    let mismatch = emit(2, 2, false).expect_err("element mismatch must decline");
    assert!(
        mismatch
            .args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == "swift_type_unsupported_not_yet" }),
        "{mismatch:?}"
    );
    assert!(
        mismatch
            .args
            .iter()
            .any(|arg| arg.name == "kind" && arg.value == "Matrix"),
        "{mismatch:?}"
    );
}

#[test]
fn bounded_list_to_multidim_tensor_honors_requested_shape() {
    let mut types = TypeTable::new();
    let float_ty = types.primitive(Primitive::Float);
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let two = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape_2x2 = types.intern_index(radix_types::IndexExpr::Tuple(vec![two, two]));
    let bounded_ty = types.intern(radix_types::Type::BoundedArray {
        element: float_ty,
        capacity: cap,
    });
    let tensor_ty = types.intern(radix_types::Type::Tensor(float_ty, shape_2x2));
    let codegen = test_codegen(&types);
    let src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(bounded_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &src,
        &radix_hir::HirConversionTarget::Type(tensor_ty),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(
        out.contains("FaberTensor<Double>.fromList(data:"),
        "multi-dimensional target should use checked fromList: {out}"
    );
    assert!(
        out.contains("shape: [2, 2]"),
        "requested [2, 2] shape must be honored: {out}"
    );
    assert!(
        !out.contains("shape: [4]"),
        "must not emit bounded capacity [4] as shape: {out}"
    );
}

#[test]
fn shape_guard_inside_call_default_throws_into_try_optional() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let two = types.intern_index(radix_types::IndexExpr::Literal(2));
    let three = types.intern_index(radix_types::IndexExpr::Literal(3));
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let fn_def = DefId(10);
    let func = radix_hir::HirFunction {
        name: interner.intern("same_rows"),
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(int_ty),
        err_ty: None,
        body: None,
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
        items: vec![radix_hir::HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: fn_def,
            kind: radix_hir::HirItemKind::Function(Box::new(func)),
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        &types,
        Box::leak(Box::new(interner)),
    );

    let mut obligations = crate::shape_boundary::SwiftShapeObligations::default();
    let call_id = HirId(42);
    obligations.calls.insert(
        call_id,
        vec![crate::shape_boundary::ShapeRelation {
            left: two,
            right: three,
            span,
            boundary: crate::shape_boundary::ShapeRelationBoundary::Call,
        }],
    );
    codegen.set_shape_obligations(obligations);
    codegen.in_call_default.set(true);

    let callee = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(fn_def),
        ty: None,
        span,
    };
    let mut arg_expr = int_expr(1);
    arg_expr.ty = Some(int_ty);
    let args = [radix_hir::HirCallArg {
        name: None,
        expr: arg_expr,
        marker: None,
        spread: false,
        span,
    }];
    let mut writer = CodeWriter::new();
    super::super::call::generate_call_expr(&codegen, call_id, &callee, &args, None, &mut writer)
        .unwrap();
    let out = writer.finish();
    assert!(
        out.starts_with("({"),
        "call inside call_default should rely on outer try? without redundant inner try?: {out}"
    );
    assert!(
        !out.starts_with("try? ") && !out.starts_with("try "),
        "call inside call_default must not emit redundant try marker: {out}"
    );
    assert!(
        out.contains(
            "throw FaberRuntimeError.error(\"tensor runtime shape boundary check failed\")"
        ),
        "shape guard inside call_default should throw FaberRuntimeError: {out}"
    );
    assert!(
        !out.contains("faberFail("),
        "shape guard inside call_default must not call faberFail: {out}"
    );
}

#[test]
fn padded_tensor_conversio_propagates_throws_from_fill_operand() {
    let mut types = TypeTable::new();
    let float_ty = types.primitive(Primitive::Float);
    let int_ty = types.primitive(Primitive::Int);
    let cap = types.intern_index(radix_types::IndexExpr::Literal(8));
    let bounded_ty = types.intern(radix_types::Type::BoundedArray {
        element: float_ty,
        capacity: cap,
    });
    let tensor_ty = types.intern(radix_types::Type::Tensor(float_ty, cap));
    let codegen = test_codegen(&types);
    codegen.handler_depth.set(1);

    let src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(bounded_ty),
        span: Span::new(0, 0),
    };
    let text_fill_src = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(types.primitive(Primitive::String)),
        span: Span::new(0, 0),
    };
    let throwing_fill = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Conversion {
            source: Box::new(text_fill_src),
            target: radix_hir::HirConversionTarget::Type(int_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(float_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &src,
        &radix_hir::HirConversionTarget::Type(tensor_ty),
        &[],
        Some(&throwing_fill),
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(
        out.starts_with("try ({ () throws -> FaberTensor<Double> in "),
        "throwing fill operand must make padding closure throws and invoke with try: {out}"
    );
}

#[test]
fn padded_tensor_conversio_resolves_aliased_numeric_element_zero() {
    let mut types = TypeTable::new();
    let float_ty = types.primitive(Primitive::Float);
    let scalar_alias = types.intern(radix_types::Type::Alias(DefId(99), float_ty));
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_ty = types.intern(radix_types::Type::BoundedArray {
        element: scalar_alias,
        capacity: cap,
    });
    let tensor_ty = types.intern(radix_types::Type::Tensor(scalar_alias, cap));
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let hir = HirModule {
        items: vec![radix_hir::HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(99),
            kind: radix_hir::HirItemKind::TypeAlias(radix_hir::HirTypeAlias {
                name: interner.intern("Scalar"),
                type_params: vec![],
                ty: float_ty,
            }),
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        &types,
        Box::leak(Box::new(interner)),
    );
    let src = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(bounded_ty),
        span,
    };
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &src,
        &radix_hir::HirConversionTarget::Type(tensor_ty),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(
        out.contains("let _fabfill: Scalar = 0.0"),
        "aliased float element must resolve to 0.0 zero fill: {out}"
    );
}

#[test]
fn list_to_cursor_conversio_propagates_throws_from_source() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let list_int_ty = types.intern(radix_types::Type::Array(int_ty));
    let cursor_int_ty = types.intern(radix_types::Type::Cursor(int_ty));
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let fn_def = DefId(77);
    let err_ty = types.primitive(Primitive::String);
    let func = radix_hir::HirFunction {
        name: interner.intern("fetch_list"),
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(list_int_ty),
        err_ty: Some(err_ty),
        body: None,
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
        items: vec![radix_hir::HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: fn_def,
            kind: radix_hir::HirItemKind::Function(Box::new(func)),
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        &types,
        Box::leak(Box::new(interner)),
    );
    codegen.handler_depth.set(1);

    let callee = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(fn_def),
        ty: None,
        span,
    };
    let throwing_list_src = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::new(), None),
        ty: Some(list_int_ty),
        span,
    };
    let mut writer = CodeWriter::new();
    super::generate_conversio_expr(
        &codegen,
        &throwing_list_src,
        &radix_hir::HirConversionTarget::Type(cursor_int_ty),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(
        out.starts_with("try ({ () throws -> FaberSyncGenerator<Int> in "),
        "throwing list source must make cursor conversion closure throws and invoke with try: {out}"
    );
}

#[test]
fn itera_campi_emits_single_subject_and_step_dispatch() {
    let span = Span::new(0, 1);
    let mut interner = Interner::new();
    let item_sym = interner.intern("item");
    let name_sym = interner.intern("name");
    let value_sym = interner.intern("value");
    let first_field = interner.intern("count");
    let second_field = interner.intern("class");

    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let text_ty = types.primitive(Primitive::String);
    let record_ty = types.intern(radix_types::Type::Record(
        [(first_field, int_ty), (second_field, text_ty)]
            .into_iter()
            .collect(),
    ));

    let item_def = DefId(1);
    let name_def = DefId(2);
    let value_def = DefId(3);
    let walk_expr = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::ForFields {
            source: Box::new(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Path(item_def),
                ty: Some(record_ty),
                span,
            }),
            name_binding: name_def,
            name_binding_name: name_sym,
            value_binding: value_def,
            value_binding_name: value_sym,
            guard: None,
            filter: None,
            authored_body: Box::new(radix_hir::HirBlock {
                discipline: Default::default(),
                statements: vec![],
                expr: None,
                breakable: None,
                end: None,
                span,
            }),
            steps: vec![
                radix_hir::HirFieldStep {
                    name: first_field,
                    body: Box::new(radix_hir::HirBlock {
                        discipline: Default::default(),
                        statements: vec![HirStatement {
                            id: HirId(12),
                            kind: HirStatementKind::Continue(None),
                            span,
                        }],
                        expr: None,
                        breakable: None,
                        end: None,
                        span,
                    }),
                },
                radix_hir::HirFieldStep {
                    name: second_field,
                    body: Box::new(radix_hir::HirBlock {
                        discipline: Default::default(),
                        statements: vec![HirStatement {
                            id: HirId(13),
                            kind: HirStatementKind::Break(None),
                            span,
                        }],
                        expr: None,
                        breakable: None,
                        end: None,
                        span,
                    }),
                },
            ],
        },
        ty: Some(types.primitive(Primitive::Void)),
        span,
    };
    let hir = HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(0),
            annotations: vec![],
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                name: interner.intern("walk"),
                type_params: vec![],
                params: vec![radix_hir::HirParam {
                    def_id: item_def,
                    name: item_sym,
                    ty: record_ty,
                    mode: radix_hir::HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span,
                }],
                cli_args: None,
                ret_ty: None,
                err_ty: None,
                body: Some(radix_hir::HirBlock {
                    discipline: Default::default(),
                    statements: vec![HirStatement {
                        id: HirId(14),
                        kind: HirStatementKind::Expr(walk_expr.clone()),
                        span,
                    }],
                    expr: None,
                    breakable: None,
                    end: None,
                    span,
                }),
                is_async: false,
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
                test: None,
            })),
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        &types,
        Box::leak(Box::new(interner)),
    );
    let mut writer = CodeWriter::new();
    crate::expr::generate_slot_expr(&codegen, &walk_expr, &mut writer).unwrap();
    let out = writer.finish();
    assert!(
        out.contains("let t10 = p_item"),
        "must capture subject once: {out}"
    );
    assert!(
        out.contains("for __faber_campi_10 in 0..<2 {"),
        "must emit step loop: {out}"
    );
    assert!(
        out.contains("let l_name = \"count\""),
        "must bind first field name: {out}"
    );
    assert!(
        out.contains("let l_value = t10.count"),
        "must bind first field value: {out}"
    );
    assert!(out.contains("continue"), "must preserve perge: {out}");
    assert!(
        out.contains("let l_name = \"class\""),
        "must keep raw keyword string: {out}"
    );
    assert!(
        out.contains("let l_value = t10.`class`"),
        "must escape keyword field ident: {out}"
    );
    assert!(out.contains("break"), "must preserve rumpe: {out}");
}

#[test]
fn itera_campi_empty_steps_evaluates_subject_once() {
    let span = Span::new(0, 1);
    let mut interner = Interner::new();
    let item_sym = interner.intern("item");
    let name_sym = interner.intern("name");
    let value_sym = interner.intern("value");

    let mut types = TypeTable::new();
    let record_ty = types.intern(radix_types::Type::Record(Default::default()));
    let item_def = DefId(1);
    let walk_expr = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::ForFields {
            source: Box::new(HirExpression {
                id: HirId(21),
                kind: HirExpressionKind::Path(item_def),
                ty: Some(record_ty),
                span,
            }),
            name_binding: DefId(2),
            name_binding_name: name_sym,
            value_binding: DefId(3),
            value_binding_name: value_sym,
            guard: None,
            filter: None,
            authored_body: Box::new(radix_hir::HirBlock {
                discipline: Default::default(),
                statements: vec![],
                expr: None,
                breakable: None,
                end: None,
                span,
            }),
            steps: vec![],
        },
        ty: Some(types.primitive(Primitive::Void)),
        span,
    };
    let hir = HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(0),
            annotations: vec![],
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                name: interner.intern("walk_empty"),
                type_params: vec![],
                params: vec![radix_hir::HirParam {
                    def_id: item_def,
                    name: item_sym,
                    ty: record_ty,
                    mode: radix_hir::HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span,
                }],
                cli_args: None,
                ret_ty: None,
                err_ty: None,
                body: Some(radix_hir::HirBlock {
                    discipline: Default::default(),
                    statements: vec![HirStatement {
                        id: HirId(22),
                        kind: HirStatementKind::Expr(walk_expr.clone()),
                        span,
                    }],
                    expr: None,
                    breakable: None,
                    end: None,
                    span,
                }),
                is_async: false,
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
                test: None,
            })),
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        &types,
        Box::leak(Box::new(interner)),
    );
    let mut writer = CodeWriter::new();
    crate::expr::generate_slot_expr(&codegen, &walk_expr, &mut writer).unwrap();
    let out = writer.finish();
    assert_eq!(out.trim(), "_ = p_item");
}

#[test]
fn empty_discerne_arm_block_emits_break() {
    let span = Span::new(0, 1);
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let codegen = test_codegen(&types);
    let scrutinee = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(int_ty),
        span,
    };
    let arms = vec![radix_hir::HirMatchArm {
        patterns: vec![],
        body: radix_hir::HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Block(radix_hir::HirBlock {
                discipline: Default::default(),
                statements: vec![],
                expr: None,
                breakable: None,
                end: None,
                span,
            }),
            ty: Some(types.primitive(Primitive::Void)),
            span,
        },
        span,
    }];
    let mut writer = CodeWriter::new();
    super::generate_discerne_expr(&codegen, &[scrutinee], &arms, &mut writer).unwrap();
    let out = writer.finish();
    assert!(
        out.contains("default:\n        break"),
        "empty default arm must emit break for Swift: {out}"
    );
}

/// `IteraRange` is unreachable from a well-formed program (a comma range head
/// lowers to nested `Itera`), so the arm keeps a named refusal rather than
/// emission; the wildcard must never own the variant.
#[test]
fn itera_range_keeps_the_named_swift_range_product_refusal() {
    let types = TypeTable::new();
    let codegen = test_codegen(&types);
    let expr = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::ForRange {
            ranges: vec![int_expr(0), int_expr(4)],
            bindings: vec![],
            body: radix_hir::HirBlock::simple(vec![], None, Span::new(0, 0)),
            mutable: false,
        },
        ty: None,
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    // The `value_if` shortcut never sees this node, so the expression route
    // reaches the refusal arm.
    let error = crate::expr::generate_expr(&codegen, &expr, &mut writer)
        .expect_err("range products keep the named Swift refusal");
    assert_eq!(issue(&error), "swift_range_product_unsupported_not_yet");
}

#[test]
fn valor_inf_unbox_has_explicit_closure_result() {
    let mut types = TypeTable::new();
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let value = types.primitive(Primitive::Value);
    let (codegen, syms) = codegen_with_names(&["boxed"], &types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::String(syms[0])),
        ty: Some(value),
        span: Span::new(0, 0),
    };
    for (recovery, catchable) in [(false, false), (true, false), (false, true)] {
        codegen.in_call_default.set(catchable);
        let fallback = int_expr(8);
        let mut writer = CodeWriter::new();
        write_valor_unbox(
            &codegen,
            &source,
            inf,
            recovery.then_some(&fallback),
            &mut writer,
        )
        .unwrap();
        let out = writer.finish();
        let signature = if catchable {
            "() throws -> Magnus in"
        } else {
            "() -> Magnus in"
        };
        assert!(out.contains(signature), "{out}");
        assert!(
            out.contains("guard let _fabval = faberValorMagnus("),
            "{out}"
        );
        assert!(
            out.contains(if recovery {
                "return 8"
            } else if catchable {
                "throw FaberRuntimeError.error(\"value to integer conversion failed\")"
            } else {
                "faberFail(\"value to integer conversion failed\", 65)"
            }),
            "{out}"
        );
        assert!(out.ends_with("return _fabval })()"), "{out}");
    }
}

#[test]
fn lane_return_exits_nested_loop_not_the_function() {
    let types = TypeTable::new();
    let (codegen, syms) = codegen_with_names(&["lane", "inner"], &types);
    let span = Span::new(0, 0);
    let stmt = |id, expr| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr),
        span,
    };
    let walk = |id, name, filum, body| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::For {
            mode: radix_hir::HirForMode::Range,
            coordinates: vec![],
            filum,
            binding: DefId(id),
            binding_name: name,
            binding_ty: None,
            iter: Box::new(HirExpression {
                id: HirId(id + 10),
                kind: HirExpressionKind::Range {
                    start: Box::new(int_expr(0)),
                    end: Box::new(int_expr(4)),
                    step: None,
                    step_fact: radix_hir::HirRangeStepFact::Unknown,
                    kind: radix_hir::HirRangeKind::Inclusive,
                    descending: false,
                    implied_start: false,
                },
                ty: None,
                span,
            }),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
            mutable: false,
        },
        ty: None,
        span,
    };
    let ret = HirStatement {
        id: HirId(3),
        kind: HirStatementKind::ReturnThread(None),
        span,
    };
    let inner = walk(2, syms[1], None, HirBlock::simple(vec![ret], None, span));
    let outer = walk(
        1,
        syms[0],
        Some(radix_hir::HirFilum {
            mode: radix_hir::HirFilumMode::Lane,
            domain: 0,
        }),
        HirBlock::simple(vec![stmt(4, inner)], None, span),
    );
    let mut writer = CodeWriter::new();
    crate::stmt::generate_block_stmts(
        &codegen,
        &HirBlock::simple(vec![stmt(5, outer)], None, span),
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(out.contains("_fab_lane_exit1: do {"), "{out}");
    assert!(out.contains("break _fab_lane_exit1"), "{out}");
}

#[test]
fn matrix_display_and_endian_words_use_simple_swift_expressions() {
    use radix_types::{BitsWidth, IndexExpr, NumericWidth, Type};
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let shape = types.intern_index(IndexExpr::Tuple(vec![]));
    let matrix = types.intern(Type::Matrix(float, shape));
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    let b64 = types.intern(Type::Bits(BitsWidth::B64));
    let bytes = types.array(b8);
    let words = types.array(b64);
    let (codegen, hints) = codegen_with_names(&["be", "le"], &types);
    let shown = crate::show::show_member(&codegen, "$0", matrix, false);
    assert!(
        shown.contains("(_fabmatrix: FaberMatrix<Double>) -> String"),
        "{shown}"
    );
    assert!(shown.contains("for _fabrow"), "{shown}");
    assert!(shown.ends_with("($0)"), "{shown}");
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![]),
        ty: Some(bytes),
        span: Span::new(0, 0),
    };
    for (hint, first, last) in [(hints[0], 56, 0), (hints[1], 0, 56)] {
        for target in [float, words] {
            let mut writer = CodeWriter::new();
            super::generate_conversio_expr(
                &codegen,
                &source,
                &radix_hir::HirConversionTarget::Type(target),
                &[hint],
                None,
                &mut writer,
            )
            .unwrap();
            let out = writer.finish();
            assert!(!out.contains("; ;"), "{out}");
            assert!(out.contains("var _fabword: UInt64 = 0"), "{out}");
            let prefix = if target == float { "" } else { "_faboffset + " };
            assert!(
                out.contains(&format!(
                    "_fabword |= UInt64(_fabbytes[{prefix}0]) << {first}"
                )),
                "{out}"
            );
            assert!(
                out.contains(&format!(
                    "_fabword |= UInt64(_fabbytes[{prefix}7]) << {last}"
                )),
                "{out}"
            );
            assert!(
                out.contains(if target == float {
                    "Double(bitPattern: _fabword)"
                } else {
                    "UInt64(truncatingIfNeeded: _fabword)"
                }),
                "{out}"
            );
        }
    }
}
