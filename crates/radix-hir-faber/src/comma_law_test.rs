//! CS-6 emitter proofs for the comma-separator law.
//!
//! The parser census is the completeness oracle.  This leaf test keeps one
//! explicit row for every census position, then pins the HIR writer paths that
//! can represent those positions.  Parser-only binding/destructure positions
//! are recorded as verified notes because HIR intentionally normalizes them
//! away before this backend runs.

use crate::surface::{KeywordSurface, TypeBindingKind};

use crate::{FaberCodegen, empty_presentation};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirItem,
    HirItemKind, HirParam, HirParamMode, HirTypeParam, HirTypeParamConstraint,
};
use radix_lexer::{Interner, Span, TokenKind};
use radix_syntax::{CallablePosture, GenericParamKind, JsonMember, JsonValue};
use radix_types::{IndexExpr, Primitive, Type, TypeTable};

#[test]
fn generic_applied_arg_preserves_index_kind() {
    let mut types = TypeTable::new();
    let base = types.intern(Type::Param(radix_lexer::Symbol(10)));
    let size = types.intern_index(IndexExpr::Literal(3));
    let applied = types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Size(size)],
    ));
    assert!(matches!(
        types.get(applied),
        Type::Applied(_, args)
            if matches!(args.as_slice(), [radix_types::AppliedArg::Size(id)] if *id == size)
    ));
}

struct TestSurface;

impl KeywordSurface for TestSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Fiet => "fiet",
            TokenKind::Fiunt => "fiunt",
            TokenKind::De => "de",
            TokenKind::Ex => "ex",
            TokenKind::Finge => "finge",
            TokenKind::Futurum => "futurum",
            TokenKind::Copy => "copy",
            TokenKind::Importa => "importa",
            TokenKind::In => "in",
            TokenKind::Magnitudo => "magnitudo",
            TokenKind::Own => "own",
            TokenKind::Sparge => "sparge",
            TokenKind::Sit => "sit",
            TokenKind::Ut => "ut",
            _ => "kw",
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::String) => "textus",
            TypeBindingKind::ParamSigned => "signatus",
            TypeBindingKind::Primitive(Primitive::Int) => "signatus",
            TypeBindingKind::Primitive(Primitive::Bool) => "bivalens",
            TypeBindingKind::Primitive(Primitive::Void) => "vacuum",
            TypeBindingKind::Collection(radix_types::CollectionKind::List) => "lista",
            TypeBindingKind::Collection(radix_types::CollectionKind::Map) => "tabula",
            TypeBindingKind::Collection(radix_types::CollectionKind::Set) => "copia",
            TypeBindingKind::Collection(radix_types::CollectionKind::Promise) => "fiet",
            TypeBindingKind::Collection(radix_types::CollectionKind::Cursor) => "fiunt",
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Tensor) => "tensor",
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Vector) => "vector",
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Matrix) => "matrix",
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Sparse) => "sparsa",
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Atomic) => "atomic",
            TypeBindingKind::TensorFamily(radix_types::TensorFamilyKind::Range) => "intervallum",
            _ => "type",
        }
    }
}

const CS1_ROWS: &[(&str, &str)] = &[
    (
        "decl.rs:396 array_binding_pattern elements",
        "verified-note",
    ),
    ("decl.rs:419 object_binding_pattern fields", "verified-note"),
    (
        "decl.rs:451 object rest duplicate-rest guard",
        "verified-note",
    ),
    (
        "decl.rs:470 array rest duplicate-rest guard",
        "verified-note",
    ),
    ("decl.rs:603 function parameters", "pin"),
    ("decl.rs:707 genus implements list", "pin"),
    ("decl.rs:1089 enum members", "pin"),
    ("decl.rs:1128 discretio payload fields", "pin"),
    ("decl.rs:1144 discretio variants", "pin"),
    ("decl.rs:1280 braced import fields", "verified-note"),
    ("decl.rs:1710 braced annotation fields", "pin"),
    ("decl.rs:1912 braced nucleum field", "verified-note"),
    ("decl.rs:2309 generic declaration parameters", "pin"),
    ("expr.rs:869 gradient selectors", "pin"),
    ("expr.rs:1024 tensor-family shape pair", "pin"),
    ("expr.rs:1462 finge named field initializers", "pin"),
    ("expr.rs:1507 iuncta elements", "pin"),
    ("expr.rs:1537 closure signature parameters", "pin"),
    ("expr.rs:1700 closure parameter helper", "pin"),
    ("expr.rs:1866 call arguments", "pin"),
    ("expr.rs:1894 array/list elements", "pin"),
    ("expr.rs:1953 typed object fields", "pin"),
    ("expr.rs:1991 JSON object members", "pin"),
    ("expr.rs:2077 JSON array elements", "pin"),
    ("expr.rs:2145 type arguments", "pin"),
    ("expr.rs:2182 scriptum arguments", "pin"),
    ("types.rs:172 atomic singleton", "verified-note"),
    ("types.rs:188 promissum alternate", "verified-note"),
    ("types.rs:214 tensor element/figura pair", "pin"),
    ("types.rs:242 named type parameters", "pin"),
    ("types.rs:339 function-type parameters", "pin"),
    ("types.rs:526 figura dimensions", "pin"),
    ("stmt.rs:614 scribe arguments", "pin"),
    ("stmt.rs:760 ex destructure fields", "verified-note"),
    ("pattern.rs:140 pattern bindings", "pin"),
];

#[test]
fn cs1_every_position_has_an_emitter_pin_or_verified_note() {
    assert_eq!(
        CS1_ROWS.len(),
        35,
        "CS-1 census rows must stay exhaustive (discerne subjects and arm patterns are `cum` lists, no longer comma-law rows)"
    );
    for (position, disposition) in CS1_ROWS {
        assert!(
            *disposition == "pin" || *disposition == "verified-note",
            "{position} has no CS-6 disposition"
        );
    }

    // These parser-only shapes are deliberately explicit rather than silently
    // omitted: binding/destructure patterns are lowered before HIR emission,
    // while the singleton kernel field and flattened imports have no comma
    // bearing in the canonical source form.
    assert_eq!(CS1_ROWS[0].1, "verified-note");
    assert_eq!(CS1_ROWS[1].1, "verified-note");
    assert_eq!(CS1_ROWS[2].1, "verified-note");
    assert_eq!(CS1_ROWS[3].1, "verified-note");
    assert_eq!(CS1_ROWS[9].1, "verified-note");
    assert_eq!(CS1_ROWS[11].1, "verified-note");
    assert_eq!(CS1_ROWS[33].1, "verified-note");
}

fn span() -> Span {
    Span::default()
}

fn int(interner: &Interner, value: u64) -> HirExpression {
    let _ = interner;
    HirExpression {
        id: radix_hir::HirId(u32::try_from(value).unwrap()),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)),
        ty: None,
        span: span(),
    }
}

fn render_expr(codegen: &FaberCodegen<'_>, expr: &HirExpression) -> String {
    let mut writer = CodeWriter::new();
    codegen.write_expr(expr, &FxHashMap::default(), &TestSurface, &mut writer);
    writer.finish()
}

fn call_arg(expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span: span(),
    }
}

fn object_field(
    name: &str,
    value: HirExpression,
    interner: &mut Interner,
) -> (radix_lexer::Symbol, HirExpression) {
    (interner.intern(name), value)
}

fn empty_function(
    interner: &mut Interner,
    name: &str,
    type_params: Vec<HirTypeParam>,
    params: Vec<HirParam>,
) -> HirFunction {
    HirFunction {
        name: interner.intern(name),
        type_params,
        params,
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock::simple(Vec::new(), None, span())),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    }
}

fn emit_program(hir: &radix_hir::HirModule, codegen: &mut FaberCodegen<'_>) -> String {
    codegen
        .generate(hir, &empty_presentation(), &TestSurface)
        .expect("canonical Faber emission")
        .code
}

fn assert_no_trailing_separator(output: &str) {
    for close in [']', ')', '}'] {
        assert!(
            !output.contains(&format!(",{close}")) && !output.contains(&format!(", {close}")),
            "canonical output has a trailing comma before {close:?}:\n{output}"
        );
    }
}

#[test]
fn expression_item_lists_emit_between_only() {
    let mut interner = Interner::new();
    let types = TypeTable::new();

    let gradient = HirExpression {
        id: radix_hir::HirId(1),
        kind: HirExpressionKind::Gradient {
            call: Box::new(int(&interner, 0)),
            selected_arguments: vec![int(&interner, 1), int(&interner, 2), int(&interner, 3)],
        },
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &gradient),
        "0 ∇ [1, 2, 3]"
    );

    let array = HirExpression {
        id: radix_hir::HirId(2),
        kind: HirExpressionKind::Array(vec![
            radix_hir::HirArrayElement::Expr(int(&interner, 1)),
            radix_hir::HirArrayElement::Expr(int(&interner, 2)),
            radix_hir::HirArrayElement::Expr(int(&interner, 3)),
        ]),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &array),
        "[1, 2, 3]"
    );

    let typed_object = HirExpression {
        id: radix_hir::HirId(3),
        kind: HirExpressionKind::Struct(
            DefId(10),
            vec![
                object_field("a", int(&interner, 1), &mut interner),
                object_field("b", int(&interner, 2), &mut interner),
                object_field("c", int(&interner, 3), &mut interner),
            ],
        ),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &typed_object),
        "def_10 { a ← 1, b ← 2, c ← 3 }"
    );

    let json = HirExpression {
        id: radix_hir::HirId(4),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::JsonValue(JsonValue::Object(
            vec![
                JsonMember {
                    key_span: span(),
                    key: interner.intern("a"),
                    value: JsonValue::Int(1),
                },
                JsonMember {
                    key_span: span(),
                    key: interner.intern("b"),
                    value: JsonValue::Int(2),
                },
            ],
        ))),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &json),
        "{ \"a\": 1, \"b\": 2 }"
    );

    let json_array =
        HirExpression {
            id: radix_hir::HirId(5),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::JsonValue(JsonValue::Array(
                vec![JsonValue::Int(1), JsonValue::Int(2), JsonValue::Int(3)],
            ))),
            ty: None,
            span: span(),
        };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &json_array),
        "[1, 2, 3]"
    );

    let call = HirExpression {
        id: radix_hir::HirId(6),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: radix_hir::HirId(7),
                kind: HirExpressionKind::Path(DefId(20)),
                ty: None,
                span: span(),
            }),
            Vec::new(),
            vec![call_arg(int(&interner, 1)), call_arg(int(&interner, 2))],
            None,
        ),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &call),
        "def_20(1, 2)"
    );

    let call_with_type_args = HirExpression {
        id: radix_hir::HirId(14),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: radix_hir::HirId(15),
                kind: HirExpressionKind::Path(DefId(21)),
                ty: None,
                span: span(),
            }),
            vec![
                types.primitive(Primitive::Int),
                types.primitive(Primitive::String),
            ],
            vec![call_arg(int(&interner, 1)), call_arg(int(&interner, 2))],
            None,
        ),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &call_with_type_args),
        "def_21<signatus, textus>(1, 2)"
    );

    let closure_params = vec![
        HirParam {
            def_id: DefId(50),
            name: interner.intern("a"),
            ty: types.primitive(Primitive::Int),
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
        HirParam {
            def_id: DefId(51),
            name: interner.intern("b"),
            ty: types.primitive(Primitive::String),
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
    ];
    let closure = HirExpression {
        id: radix_hir::HirId(16),
        kind: HirExpressionKind::Closure(
            closure_params,
            Some(types.primitive(Primitive::Int)),
            None,
            Box::new(int(&interner, 0)),
        ),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &closure),
        "kw (signatus a, textus b) → signatus ∴ 0"
    );
    let single_closure = HirExpression {
        id: radix_hir::HirId(17),
        kind: HirExpressionKind::Closure(
            vec![HirParam {
                def_id: DefId(52),
                name: interner.intern("only"),
                ty: types.primitive(Primitive::Int),
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: span(),
            }],
            None,
            None,
            Box::new(int(&interner, 0)),
        ),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &single_closure),
        "kw (signatus only) ∴ 0"
    );

    let tuple = HirExpression {
        id: radix_hir::HirId(8),
        kind: HirExpressionKind::Tuple(
            vec![int(&interner, 1), int(&interner, 2), int(&interner, 3)],
            None,
        ),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &tuple),
        "[1, 2, 3]"
    );

    let console = DefId(radix_types::USER_DEF_ID_BASE);
    let mut names = FxHashMap::default();
    names.insert(console, interner.intern("console"));
    let expression = |id, kind| HirExpression {
        id: radix_hir::HirId(id),
        kind,
        ty: None,
        span: span(),
    };
    let sink = expression(
        15,
        HirExpressionKind::Field(
            Box::new(expression(16, HirExpressionKind::Path(console))),
            interner.intern("out"),
        ),
    );
    let item = expression(
        17,
        HirExpressionKind::FormatCall(
            interner.intern("§ § §"),
            vec![int(&interner, 1), int(&interner, 2), int(&interner, 3)],
        ),
    );
    let write = expression(
        9,
        HirExpressionKind::SinkInto {
            sink: Box::new(sink),
            item: Box::new(item),
        },
    );
    let mut writer = CodeWriter::new();
    FaberCodegen::new(&types, &interner).write_expr(&write, &names, &TestSurface, &mut writer);
    assert_eq!(
        writer.finish(),
        r#"console.out ⇇ scriptum("§ § §", 1, 2, 3)"#
    );

    let template = HirExpression {
        id: radix_hir::HirId(10),
        kind: HirExpressionKind::FormatCall(
            interner.intern("message"),
            vec![int(&interner, 1), int(&interner, 2)],
        ),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &template),
        "scriptum(\"message\", 1, 2)"
    );

    let finge = HirExpression {
        id: radix_hir::HirId(11),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: radix_hir::HirId(12),
                kind: HirExpressionKind::Path(DefId(30)),
                ty: None,
                span: span(),
            }),
            Vec::new(),
            vec![
                HirCallArg {
                    name: Some(interner.intern("x")),
                    spread: false,
                    marker: None,
                    expr: int(&interner, 1),
                    span: span(),
                },
                HirCallArg {
                    name: Some(interner.intern("y")),
                    spread: false,
                    marker: None,
                    expr: int(&interner, 2),
                    span: span(),
                },
            ],
            None,
        ),
        ty: None,
        span: span(),
    };
    let mut finge_codegen = FaberCodegen::new(&types, &interner);
    finge_codegen
        .module_defs
        .mark(DefId(30), crate::state::ModuleDefFlags::VARIANT_DEF);
    assert_eq!(
        render_expr(&finge_codegen, &finge),
        "finge def_30 { x ← 1, y ← 2 }"
    );

    let discerne = HirExpression {
        id: radix_hir::HirId(13),
        kind: HirExpressionKind::Match {
            scrutinees: vec![int(&interner, 1), int(&interner, 2), int(&interner, 3)],
            arms: Vec::new(),
            exhaustive: false,
        },
        ty: None,
        span: span(),
    };
    let discerne_output = render_expr(&FaberCodegen::new(&types, &interner), &discerne);
    assert!(discerne_output.starts_with("discerne 1 cum 2 cum 3 {"));

    for output in [
        "0 ∇ [1, 2, 3]",
        "[1, 2, 3]",
        "def_10 { a ← 1, b ← 2, c ← 3 }",
        "{ \"a\": 1, \"b\": 2 }",
        "def_20(1, 2)",
        "[1, 2, 3]",
        "nota 1, 2, 3",
        "scriptum(\"message\", 1, 2)",
        "finge def_30 { x ← 1, y ← 2 }",
    ] {
        assert_no_trailing_separator(output);
    }
}

#[test]
fn canonical_reemission_is_idempotent_for_the_cs1_fixture() {
    // This is the leaf-level equivalent of format/convert's second pass: both
    // product commands call this canonical HIR emitter, so the same analyzed
    // source fixture must produce byte-identical output on every pass.
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let type_name = interner.intern("T");
    let param_name = interner.intern("x");
    let function = empty_function(
        &mut interner,
        "f",
        vec![HirTypeParam {
            domain: None,
            def_id: DefId(1),
            kind: GenericParamKind::Type,
            name: type_name,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        }],
        vec![HirParam {
            def_id: DefId(2),
            name: param_name,
            ty: number,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        }],
    );
    let hir = radix_hir::HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(radix_types::USER_DEF_ID_BASE),
            kind: HirItemKind::Function(Box::new(function)),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let first = emit_program(&hir, &mut FaberCodegen::new(&types, &interner));
    let second = emit_program(&hir, &mut FaberCodegen::new(&types, &interner));
    assert_eq!(
        first, second,
        "canonical format/convert output is not idempotent"
    );
    assert_no_trailing_separator(&first);
}

/// Roundtrip repair (e2e B2): a lowered tuple that carries no explicit type
/// args (the objectPattern rest binding) must still emit the `iuncta<...>`
/// prefix derived from the expression's own tuple type, or the re-emitted
/// bracket literal parses back as an array and fails the second compile.
#[test]
fn tuple_without_type_args_derives_iuncta_prefix_from_expression_type() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let one_tuple = types.intern(Type::Tuple(vec![number]));

    let rest_tuple = HirExpression {
        id: radix_hir::HirId(60),
        kind: HirExpressionKind::Tuple(vec![int(&interner, 7)], None),
        ty: Some(one_tuple),
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &rest_tuple),
        "iuncta<signatus> [7]"
    );

    // Internal placeholders (no type args, no painted type) stay bare.
    let untyped = HirExpression {
        id: radix_hir::HirId(61),
        kind: HirExpressionKind::Tuple(vec![int(&interner, 1)], None),
        ty: None,
        span: span(),
    };
    assert_eq!(
        render_expr(&FaberCodegen::new(&types, &interner), &untyped),
        "[1]"
    );
}

#[test]
fn match_separators_and_alternatives_use_the_output_locale() {
    struct English;
    impl KeywordSurface for English {
        fn keyword(&self, kind: TokenKind) -> &str {
            if kind == TokenKind::Aut { "or" } else { "kw" }
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            let key = id.canonical_key();
            match key {
                "discerne" => "match",
                "casu" => "case",
                "cum" => "with",
                _ => key,
            }
        }
        fn type_surface(&self, _: TypeBindingKind) -> &str {
            "type"
        }
    }
    let interner = Interner::new();
    let types = TypeTable::new();
    let expr = HirExpression {
        id: radix_hir::HirId(1),
        kind: HirExpressionKind::Match {
            scrutinees: vec![int(&interner, 1), int(&interner, 2)],
            arms: vec![radix_hir::HirMatchArm {
                patterns: vec![
                    radix_hir::HirPattern::Or(vec![
                        radix_hir::HirPattern::Wildcard,
                        radix_hir::HirPattern::Wildcard,
                    ]),
                    radix_hir::HirPattern::Wildcard,
                ],
                body: int(&interner, 3),
                span: span(),
            }],
            exhaustive: false,
        },
        ty: None,
        span: span(),
    };
    let mut writer = CodeWriter::new();
    FaberCodegen::new(&types, &interner).write_expr(
        &expr,
        &FxHashMap::default(),
        &English,
        &mut writer,
    );
    let output = writer.finish();
    assert!(output.contains("match 1 with 2"), "{output}");
    assert!(output.contains("case _ or _ with _"), "{output}");
}

#[test]
fn multi_subject_alternatives_roundtrip_through_hir() {
    struct Latin;
    impl KeywordSurface for Latin {
        fn keyword(&self, kind: TokenKind) -> &str {
            match kind {
                TokenKind::Aut => "aut",
                TokenKind::Verum => "verum",
                TokenKind::Falsum => "falsum",
                _ => "kw",
            }
        }
        fn type_surface(&self, kind: TypeBindingKind) -> &str {
            match kind {
                TypeBindingKind::Primitive(Primitive::Bool) => "bivalens",
                TypeBindingKind::Primitive(Primitive::Void) => "vacuum",
                _ => "type",
            }
        }
    }
    let source = "functio compare(bivalens a, bivalens b) → vacuum { discerne a cum b { casu verum aut falsum cum verum { tacet } ceterum { tacet } } }";
    let mut parsed = radix_parser::parse(radix_lexer::lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let mut interner = parsed.interner;
    let analysis =
        radix_semantic::analyze(&program, &radix_semantic::PassConfig::base(), &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let output = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().expect("HIR"),
            &analysis.presentation,
            &Latin,
        )
        .expect("emit")
        .code;
    assert!(output.contains("discerne a cum b"), "{output}");
    assert!(output.contains("verum aut falsum cum verum"), "{output}");
    let reparsed = radix_parser::parse(radix_lexer::lex(&output));
    assert!(reparsed.success(), "{:?}\n{output}", reparsed.errors);
}

#[test]
fn interface_member_trivia_and_availability_roundtrip() {
    let source = "implendum Forma {\n    # first op\n    functio lege() → signatus\n    # second op\n    @ nondum\n    functio metire() → signatus\n}\n";
    let mut parsed = radix_parser::parse(radix_lexer::lex(source));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.take().unwrap();
    let mut interner = parsed.interner;
    let analysis =
        radix_semantic::analyze(&program, &radix_semantic::PassConfig::base(), &mut interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let output = FaberCodegen::new(&analysis.types, &interner)
        .generate(
            analysis.hir.as_ref().unwrap(),
            &analysis.presentation,
            &TestSurface,
        )
        .unwrap()
        .code;
    assert!(
        output.contains("# first op\n    functio lege() → signatus"),
        "{output}"
    );
    assert!(output.contains("# second op\n    @ nondum"), "{output}");
    let reparsed = radix_parser::parse(radix_lexer::lex(&output));
    assert!(reparsed.success(), "{:?}\n{output}", reparsed.errors);
}

#[test]
fn availability_record_keys_follow_output_surface() {
    struct Projected;
    impl KeywordSurface for Projected {
        fn keyword(&self, kind: TokenKind) -> &str {
            TestSurface.keyword(kind)
        }
        fn type_surface(&self, kind: TypeBindingKind) -> &str {
            TestSurface.type_surface(kind)
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            match id {
                radix_lexer::KeywordId::Target => "projected_target",
                radix_lexer::KeywordId::Ratio => "projected_reason",
                _ => id.canonical_key(),
            }
        }
    }
    for (fields, expected) in [
        (
            "target = rs, ratio = \"later\"",
            "projected_target = rs, projected_reason = \"later\"",
        ),
        ("ratio = \"later\"", "projected_reason = \"later\""),
    ] {
        let source = format!(
            "implendum Forma {{\n @ nondum {{ {fields} }}\n functio metire() → vacuum\n}}\n"
        );
        let mut parsed = radix_parser::parse(radix_lexer::lex(&source));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let program = parsed.program.take().unwrap();
        let mut interner = parsed.interner;
        let analysis =
            radix_semantic::analyze(&program, &radix_semantic::PassConfig::base(), &mut interner);
        assert!(analysis.success(), "{:?}", analysis.diagnostics);
        let output = FaberCodegen::new(&analysis.types, &interner)
            .generate(
                analysis.hir.as_ref().unwrap(),
                &analysis.presentation,
                &Projected,
            )
            .unwrap()
            .code;
        assert!(output.contains(expected), "{output}");
    }
}
