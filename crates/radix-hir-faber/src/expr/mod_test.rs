use crate::state::{ExprWitnessFlags, ModuleDefFlags};
use crate::surface::{KeywordSurface, TypeBindingKind};
use crate::{FaberCodegen, empty_presentation};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirCatch, HirConversionTarget,
    HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirNonNullKind, HirObjectField,
    HirObjectKey, HirOptionalChainKind, HirOwnerRef, HirStatement, HirStatementKind, HirStoreKind,
    HirStoreSite, HirTypeForm, HirTypeFormHead, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Interner, Span, Symbol, TokenKind};
use radix_types::{Primitive, TypeId, TypeTable};

struct ExprTestSurface;

impl KeywordSurface for ExprTestSurface {
    fn keyword(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Ego => "ego",
            TokenKind::Ex => "ex",
            TokenKind::De => "de",
            TokenKind::In => "in",
            TokenKind::Et => "et",
            TokenKind::Aut => "aut",
            TokenKind::Vel => "vel",
            TokenKind::Via => "via",
            TokenKind::Cape => "cape",
            TokenKind::Capta => "capta",
            TokenKind::Finge => "finge",
            TokenKind::Sparge => "sparge",
            TokenKind::Adfirma => "adfirma",
            TokenKind::Mori => "mori",
            TokenKind::Iace => "iace",
            TokenKind::Non => "non",
            TokenKind::Est => "est",
            TokenKind::Itera => "itera",
            TokenKind::Apud => "apud",
            TokenKind::Axis => "axis",
            TokenKind::Magnitudo => "magnitudo",
            TokenKind::Clausura => "clausura",
            TokenKind::Praefixum => "praefixum",
            TokenKind::Cede => "cede",
            TokenKind::Ut => "ut",
            TokenKind::Own => "own",
            TokenKind::Copy => "copy",
            _ => "kw",
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &'static str {
        match kind {
            TypeBindingKind::Primitive(Primitive::None) => "nihil",
            TypeBindingKind::ParamSigned => "signatus",
            TypeBindingKind::Primitive(Primitive::Int) => "signatus",
            TypeBindingKind::Primitive(Primitive::Float) => "fractus",
            TypeBindingKind::Primitive(Primitive::String) => "textus",
            TypeBindingKind::Primitive(Primitive::Bool) => "bivalens",
            TypeBindingKind::Primitive(Primitive::Value) => "valor",
            _ => "ty",
        }
    }

    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        Some(canonical.to_owned())
    }
}

fn span() -> Span {
    Span { start: 0, end: 1 }
}

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: span(),
    }
}

fn int_expr(id: u32, value: u64) -> HirExpression {
    expr(id, HirExpressionKind::Literal(HirLiteral::Int(value)))
}

fn render(
    codegen: &FaberCodegen<'_>,
    expression: &HirExpression,
    names: &FxHashMap<DefId, Symbol>,
) -> String {
    let mut writer = CodeWriter::new();
    codegen.write_expr(expression, names, &ExprTestSurface, &mut writer);
    writer.finish()
}

#[test]
fn transparent_implicit_conversio_and_widen_unwrap_without_extra_syntax() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let num_ty = types.primitive(Primitive::Int);
    let codegen = FaberCodegen::new(&types, &interner);

    let implicit_conv = expr(
        1,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(int_expr(2, 7)),
            target: HirConversionTarget::Type(num_ty),
            params: Vec::new(),
            recovery: None,
            implicit: Some(HirStoreSite {
                kind: HirStoreKind::Declaration,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            }),
        },
    );
    assert_eq!(render(&codegen, &implicit_conv, &FxHashMap::default()), "7");

    let widened = expr(
        3,
        HirExpressionKind::Widen {
            operand: Box::new(int_expr(4, 9)),
            from: num_ty,
            to: num_ty,
        },
    );
    assert_eq!(render(&codegen, &widened, &FxHashMap::default()), "9");
}

#[test]
fn inferred_constructor_and_empty_dense_witnesses_restore_authored_forms() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let num_ty = types.primitive(Primitive::Int);
    let mut codegen = FaberCodegen::new(&types, &interner);

    // Inferred empty tensor constructor (`_ {}`)
    codegen
        .presentation
        .expr_surface
        .insert_flag(HirId(10), ExprWitnessFlags::INFERRED_CONSTRUCTOR);
    let vacua = expr(10, HirExpressionKind::Empty);
    assert_eq!(render(&codegen, &vacua, &FxHashMap::default()), "_ {}");

    // Inferred bracket literal with ascription site (`_ [1, 2]`)
    codegen
        .presentation
        .expr_surface
        .insert_flag(HirId(11), ExprWitnessFlags::INFERRED_CONSTRUCTOR);
    codegen.presentation.authored_type_forms.insert(
        HirTypeSite {
            owner: HirOwnerRef::Hir(HirId(11)),
            slot: HirTypeSlot::AscriptionTarget,
        },
        HirTypeForm {
            ty: num_ty,
            head: HirTypeFormHead::Infer,
            args: Vec::new(),
            label: None,
        },
    );
    let arr = expr(
        11,
        HirExpressionKind::Array(vec![
            HirArrayElement::Expr(int_expr(12, 1)),
            HirArrayElement::Expr(int_expr(13, 2)),
        ]),
    );
    assert_eq!(render(&codegen, &arr, &FxHashMap::default()), "_ [1, 2]");

    // Empty-dense witness restores localized `vacua`
    codegen
        .presentation
        .expr_surface
        .insert_flag(HirId(14), ExprWitnessFlags::EMPTY_DENSE);
    let dense = expr(14, HirExpressionKind::Array(Vec::new()));
    assert_eq!(render(&codegen, &dense, &FxHashMap::default()), "vacua");
}

#[test]
fn left_associative_binary_grouping_drops_left_parens_and_keeps_right_parens() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let codegen = FaberCodegen::new(&types, &interner);

    // (1 + 2) + 3 -> "1 + 2 + 3"
    let left_nested = expr(
        1,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(expr(
                2,
                HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(int_expr(3, 1)),
                    Box::new(int_expr(4, 2)),
                ),
            )),
            Box::new(int_expr(5, 3)),
        ),
    );
    assert_eq!(
        render(&codegen, &left_nested, &FxHashMap::default()),
        "1 + 2 + 3"
    );

    // 1 + (2 + 3) -> "1 + (2 + 3)"
    let right_nested = expr(
        6,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(int_expr(7, 1)),
            Box::new(expr(
                8,
                HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(int_expr(9, 2)),
                    Box::new(int_expr(10, 3)),
                ),
            )),
        ),
    );
    assert_eq!(
        render(&codegen, &right_nested, &FxHashMap::default()),
        "1 + (2 + 3)"
    );
}

#[test]
fn glyph_method_calls_reemit_extrema_rounding_radicals_and_transpose() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_max = interner.intern("maximus");
    let sym_floor = interner.intern("floor");
    let sym_sqrt = interner.intern("sqrt");
    let sym_trans = interner.intern("transposita");
    let sym_x = interner.intern("x");
    let mut names = FxHashMap::default();
    names.insert(DefId(1), sym_x);

    let mut codegen = FaberCodegen::new(&types, &interner);
    for id in [10, 20, 30, 40] {
        codegen
            .presentation
            .expr_surface
            .insert_flag(HirId(id), ExprWitnessFlags::GLYPH);
    }
    codegen
        .presentation
        .expr_surface
        .insert_flag(HirId(50), ExprWitnessFlags::RADICAL_QUARTA);

    let x_path = || expr(99, HirExpressionKind::Path(DefId(1)));

    let extrema = expr(
        10,
        HirExpressionKind::MethodCall(
            Box::new(x_path()),
            sym_max,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                expr: int_expr(11, 5),
                marker: None,
                spread: false,
                span: span(),
            }],
            None,
        ),
    );
    assert_eq!(render(&codegen, &extrema, &names), "x ⊔ 5");

    let floor = expr(
        20,
        HirExpressionKind::MethodCall(Box::new(x_path()), sym_floor, Vec::new(), Vec::new(), None),
    );
    assert_eq!(render(&codegen, &floor, &names), "⌊x⌋");

    let sqrt = expr(
        30,
        HirExpressionKind::MethodCall(Box::new(x_path()), sym_sqrt, Vec::new(), Vec::new(), None),
    );
    assert_eq!(render(&codegen, &sqrt, &names), "√ x");

    let transpose = expr(
        40,
        HirExpressionKind::MethodCall(Box::new(x_path()), sym_trans, Vec::new(), Vec::new(), None),
    );
    assert_eq!(render(&codegen, &transpose, &names), "x ⊺");

    let fourth_root = expr(
        50,
        HirExpressionKind::MethodCall(
            Box::new(expr(
                51,
                HirExpressionKind::MethodCall(
                    Box::new(x_path()),
                    sym_sqrt,
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
            )),
            sym_sqrt,
            Vec::new(),
            Vec::new(),
            None,
        ),
    );
    assert_eq!(render(&codegen, &fourth_root, &names), "∜ x");
}

#[test]
fn glyph_method_calls_reemit_set_inclusion_glyphs_at_comparison_precedence() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_subset = interner.intern("subset");
    let sym_subseteq = interner.intern("subseteq");
    let sym_supset = interner.intern("supset");
    let sym_supseteq = interner.intern("supseteq");
    let sym_a = interner.intern("a");
    let sym_b = interner.intern("b");
    let mut names = FxHashMap::default();
    names.insert(DefId(1), sym_a);
    names.insert(DefId(2), sym_b);

    let mut codegen = FaberCodegen::new(&types, &interner);
    for id in [10, 20, 30, 40] {
        codegen
            .presentation
            .expr_surface
            .insert_flag(HirId(id), ExprWitnessFlags::GLYPH);
    }

    let path = |id, def| expr(id, HirExpressionKind::Path(DefId(def)));
    let call = |id, sym| {
        expr(
            id,
            HirExpressionKind::MethodCall(
                Box::new(path(id + 1, 1)),
                sym,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    expr: path(id + 2, 2),
                    marker: None,
                    spread: false,
                    span: span(),
                }],
                None,
            ),
        )
    };

    assert_eq!(render(&codegen, &call(10, sym_subset), &names), "a ⊂ b");
    assert_eq!(render(&codegen, &call(20, sym_subseteq), &names), "a ⊆ b");
    assert_eq!(render(&codegen, &call(30, sym_supset), &names), "a ⊃ b");
    assert_eq!(render(&codegen, &call(40, sym_supseteq), &names), "a ⊇ b");
    // Without GLYPH flag, explicit method calls stay method calls.
    assert_eq!(
        render(&codegen, &call(50, sym_subseteq), &names),
        "a.subseteq(b)"
    );

    // Comparison precedence (5) is tighter than `et` (3) and `≡` (4), looser than `non` (12).
    let and_expr = expr(
        60,
        HirExpressionKind::Binary(
            HirBinOp::And,
            Box::new(call(10, sym_subset)),
            Box::new(call(40, sym_supseteq)),
        ),
    );
    assert_eq!(render(&codegen, &and_expr, &names), "a ⊂ b et a ⊇ b");

    let not_expr = expr(
        61,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Not, Box::new(call(20, sym_subseteq))),
    );
    assert_eq!(render(&codegen, &not_expr, &names), "¬ (a ⊆ b)");
}

#[test]
fn verte_constructors_emit_struct_spread_template_and_ascription() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let num_ty = types.primitive(Primitive::Int);
    let point_def = DefId(10);
    let point_ty = types.intern(radix_types::Type::Struct(point_def));
    let forma_def = DefId(11);
    let forma_ty = types.intern(radix_types::Type::Struct(forma_def));

    let sym_point = interner.intern("Point");
    let sym_forma = interner.intern("forma");
    let sym_x = interner.intern("x");
    let sym_base = interner.intern("base");
    let sym_template = interner.intern("template");
    let sym_params = interner.intern("params");
    let sym_hello = interner.intern("hi §");

    let mut names = FxHashMap::default();
    names.insert(point_def, sym_point);
    names.insert(forma_def, sym_forma);
    names.insert(DefId(12), sym_base);

    let int_ty = types.intern(radix_types::Type::Primitive(radix_types::Primitive::Int));
    let sym_raw = interner.intern("300");
    let codegen = FaberCodegen::new(&types, &interner);

    // Struct constructor with field + copy-with-changes spread (`Point { x ← 1 } ex base`)
    let struct_ctor = expr(
        1,
        HirExpressionKind::Ascribe {
            source: Box::new(expr(2, HirExpressionKind::Empty)),
            target: point_ty,
            entries: Some(vec![
                HirObjectField {
                    key: HirObjectKey::Ident(sym_x),
                    value: Some(int_expr(3, 1)),
                },
                HirObjectField {
                    key: HirObjectKey::Spread(expr(4, HirExpressionKind::Path(DefId(12)))),
                    value: None,
                },
            ]),
        },
    );
    assert_eq!(
        render(&codegen, &struct_ctor, &names),
        "Point { x ← 1 } ex base"
    );

    // Conversion-directed struct field (`Point { x ↤ "300" ⊥ 0 }`)
    let mut conv_codegen = FaberCodegen::new(&types, &interner);
    conv_codegen
        .presentation
        .expr_surface
        .insert_flag(HirId(30), ExprWitnessFlags::FIELD_CONVERSION_ASSIGN);
    let conv_field_ctor = expr(
        31,
        HirExpressionKind::Ascribe {
            source: Box::new(expr(32, HirExpressionKind::Empty)),
            target: point_ty,
            entries: Some(vec![HirObjectField {
                key: HirObjectKey::Ident(sym_x),
                value: Some(expr(
                    30,
                    HirExpressionKind::Conversion {
                        source: Box::new(expr(
                            33,
                            HirExpressionKind::Literal(HirLiteral::String(sym_raw)),
                        )),
                        target: radix_hir::HirConversionTarget::Type(int_ty),
                        params: Vec::new(),
                        recovery: Some(Box::new(int_expr(34, 0))),
                        route: None,
                        implicit: None,
                    },
                )),
            }]),
        },
    );
    assert_eq!(
        render(&conv_codegen, &conv_field_ctor, &names),
        "Point { x ↤ \"300\" ⊥ 0 }"
    );

    // `forma` template capture (`hi §`(42))
    let forma_ctor = expr(
        5,
        HirExpressionKind::Ascribe {
            source: Box::new(expr(6, HirExpressionKind::Empty)),
            target: forma_ty,
            entries: Some(vec![
                HirObjectField {
                    key: HirObjectKey::Ident(sym_template),
                    value: Some(expr(
                        7,
                        HirExpressionKind::Literal(HirLiteral::String(sym_hello)),
                    )),
                },
                HirObjectField {
                    key: HirObjectKey::Ident(sym_params),
                    value: Some(expr(
                        8,
                        HirExpressionKind::Array(vec![HirArrayElement::Expr(int_expr(9, 42))]),
                    )),
                },
            ]),
        },
    );
    assert_eq!(render(&codegen, &forma_ctor, &names), "`hi §`(42)");

    // Ordinary ascription with binary source (`(1 + 2) ∷ numerus`)
    let ascription = expr(
        10,
        HirExpressionKind::Ascribe {
            source: Box::new(expr(
                11,
                HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(int_expr(12, 1)),
                    Box::new(int_expr(13, 2)),
                ),
            )),
            target: num_ty,
            entries: None,
        },
    );
    assert_eq!(render(&codegen, &ascription, &names), "(1 + 2) ∷ signatus");
}

#[test]
fn explicit_conversio_and_postfix_chains_preserve_hints_defaults_and_delimiters() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let num_ty = types.primitive(Primitive::Int);
    let sym_x = interner.intern("x");
    let sym_field = interner.intern("len");
    let sym_hint = interner.intern("trunca");
    let mut names = FxHashMap::default();
    names.insert(DefId(1), sym_x);

    let codegen = FaberCodegen::new(&types, &interner);

    let conv = expr(
        1,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(expr(2, HirExpressionKind::Path(DefId(1)))),
            target: HirConversionTarget::Type(num_ty),
            params: vec![sym_hint],
            recovery: Some(Box::new(int_expr(3, 0))),
            implicit: None,
        },
    );
    assert_eq!(
        render(&codegen, &conv, &names),
        "x ↦ signatus via trunca ⊥ 0"
    );

    let opt_chain = expr(
        4,
        HirExpressionKind::OptionalChain(
            Box::new(expr(5, HirExpressionKind::Path(DefId(1)))),
            HirOptionalChainKind::Member(sym_field),
        ),
    );
    assert_eq!(render(&codegen, &opt_chain, &names), "x?len");

    let non_null = expr(
        6,
        HirExpressionKind::NonNull(
            Box::new(expr(7, HirExpressionKind::Path(DefId(1)))),
            HirNonNullKind::Index(Box::new(int_expr(8, 0))),
        ),
    );
    assert_eq!(render(&codegen, &non_null, &names), "x![0]");
}

#[test]
fn handled_fac_block_and_malformed_carried_reduce_behave_as_contracted() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_err = interner.intern("err");
    let sym_carry = interner.intern("acc");
    let mut names = FxHashMap::default();
    names.insert(DefId(1), sym_err);
    names.insert(DefId(2), sym_carry);

    let mut codegen = FaberCodegen::new(&types, &interner);
    codegen
        .module_defs
        .mark(DefId(50), ModuleDefFlags::SELF_DEF);
    assert_eq!(
        render(
            &codegen,
            &expr(1, HirExpressionKind::Path(DefId(50))),
            &names
        ),
        "ego"
    );

    let handled = expr(
        2,
        HirExpressionKind::Handled {
            body: HirBlock::simple(Vec::new(), Some(Box::new(int_expr(3, 1))), span()),
            catch: Box::new(HirCatch {
                binding_def_id: DefId(1),
                binding_name: sym_err,
                binding_ty: None,
                body: HirBlock::simple(Vec::new(), Some(Box::new(int_expr(4, 0))), span()),
                span: span(),
            }),
        },
    );
    assert_eq!(
        render(&codegen, &handled, &names),
        "fac {\n    1\n}\ncape err {\n    0\n}"
    );

    // Malformed CarriedReduce (levels = 0) records a deferred error via generate()
    let bad_reduce = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(10),
                kind: HirStatementKind::Expr(expr(
                    11,
                    HirExpressionKind::CarriedReduce {
                        init: Box::new(int_expr(12, 0)),
                        carry: (DefId(2), sym_carry),
                        levels: 0,
                        nest: Box::new(int_expr(13, 1)),
                        state_ty: Some(TypeId(0)),
                    },
                )),
                span: span(),
            }],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let err = codegen
        .generate(&bad_reduce, &empty_presentation(), &ExprTestSurface)
        .expect_err("malformed carried reduce must fail closed");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "carried_reduce_malformed_nest"),
        "expected carried_reduce_malformed_nest issue, got {:?}",
        err.args
    );
}

#[test]
fn bitwise_not_emits_tilde_operator_glyph() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_x = interner.intern("x");
    let mut names = FxHashMap::default();
    names.insert(DefId(1), sym_x);

    let codegen = FaberCodegen::new(&types, &interner);
    let bitnot = expr(
        1,
        HirExpressionKind::Unary(
            radix_hir::HirUnOp::BitNot,
            Box::new(expr(2, HirExpressionKind::Path(DefId(1)))),
        ),
    );
    let rendered = render(&codegen, &bitnot, &names);
    assert_eq!(rendered, "∼ x");
    let double = expr(
        3,
        HirExpressionKind::Unary(radix_hir::HirUnOp::BitNot, Box::new(bitnot)),
    );
    assert_eq!(render(&codegen, &double, &names), "∼ (∼ x)");
}

#[test]
fn logical_not_emits_glyph_unconditionally() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_flag = interner.intern("flag");
    let mut names = FxHashMap::default();
    names.insert(DefId(1), sym_flag);

    let mut codegen = FaberCodegen::new(&types, &interner);
    let legacy_not = expr(
        1,
        HirExpressionKind::Unary(
            radix_hir::HirUnOp::Not,
            Box::new(expr(2, HirExpressionKind::Path(DefId(1)))),
        ),
    );
    assert_eq!(render(&codegen, &legacy_not, &names), "¬ flag");

    codegen
        .presentation
        .expr_surface
        .insert_flag(HirId(3), ExprWitnessFlags::GLYPH);
    let glyph_not = expr(
        3,
        HirExpressionKind::Unary(
            radix_hir::HirUnOp::Not,
            Box::new(expr(4, HirExpressionKind::Path(DefId(1)))),
        ),
    );
    assert_eq!(render(&codegen, &glyph_not, &names), "¬ flag");
}

#[test]
fn reverse_membership_emits_preserving_order_and_comparison_precedence() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_xs = interner.intern("xs");
    let sym_a = interner.intern("a");
    let sym_b = interner.intern("b");
    let mut names = FxHashMap::default();
    names.insert(DefId(1), sym_xs);
    names.insert(DefId(2), sym_a);
    names.insert(DefId(3), sym_b);

    let contains = expr(
        10,
        HirExpressionKind::Binary(
            HirBinOp::Contains,
            Box::new(expr(11, HirExpressionKind::Path(DefId(1)))),
            Box::new(expr(12, HirExpressionKind::Path(DefId(2)))),
        ),
    );
    let not_contains = expr(
        13,
        HirExpressionKind::Binary(
            HirBinOp::NotContains,
            Box::new(expr(14, HirExpressionKind::Path(DefId(1)))),
            Box::new(expr(15, HirExpressionKind::Path(DefId(3)))),
        ),
    );
    let nested = expr(
        16,
        HirExpressionKind::Binary(
            HirBinOp::And,
            Box::new(contains.clone()),
            Box::new(expr(
                17,
                HirExpressionKind::Unary(radix_hir::HirUnOp::Not, Box::new(not_contains.clone())),
            )),
        ),
    );
    let chained = expr(
        18,
        HirExpressionKind::Binary(
            HirBinOp::NotContains,
            Box::new(contains.clone()),
            Box::new(expr(19, HirExpressionKind::Path(DefId(3)))),
        ),
    );

    for style in [
        crate::FormatStyle::Common,
        crate::FormatStyle::Canonical,
        crate::FormatStyle::Compact,
    ] {
        let codegen = FaberCodegen::new(&types, &interner).with_format_style(style);
        assert_eq!(render(&codegen, &contains, &names), "xs ∋ a");
        assert_eq!(render(&codegen, &not_contains, &names), "xs ∌ b");
        assert_eq!(render(&codegen, &nested, &names), "xs ∋ a et ¬ (xs ∌ b)");
        assert_eq!(render(&codegen, &chained, &names), "(xs ∋ a) ∌ b");
    }
}
