use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirArrayElement, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, Primitive, TypeTable};

#[test]
fn non_null_projection_checks_nullable_union_storage() {
    use crate::expr::ExprEmitter;
    use radix_hir::{DefId, HirItem, HirItemKind, HirNonNullKind, HirStruct};
    use radix_types::Type;

    let mut interner = Interner::new();
    let name = interner.intern("bb0");
    let field = interner.intern("terminator");
    let mut types = TypeTable::new();
    let record = types.intern(Type::Struct(DefId(10)));
    let none = types.primitive(Primitive::None);
    let nullable = types.intern(Type::Union(vec![record, none]));
    let span = Span::default();
    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(20),
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name,
                type_params: vec![],
                fields: vec![],
                methods: vec![],
                implements: vec![],
            }),
            span,
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let source = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(20)),
        ty: Some(record),
        span,
    };
    for (storage, needs_unwrap) in [(nullable, true), (record, false)] {
        codegen.replace_binding_type(DefId(20), storage);
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        super::option::generate_non_null_expr_with_emitter(
            &mut emitter,
            &source,
            &HirNonNullKind::Member(field),
        )
        .expect("non-null projection emits");
        let code = writer.finish();
        assert_eq!(code.contains(".unwrap()"), needs_unwrap, "{code}");
        assert!(code.ends_with(".terminator"), "{code}");
    }
}

fn emit_vector_slice(
    start: u64,
    end: u64,
    step: Option<u64>,
    kind: HirRangeKind,
    sliced_width: u64,
) -> String {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let width4 = types.intern_index(IndexExpr::Literal(4));
    let vec4_ty = types.intern(Type::Vector(f32_ty, width4));
    let width_out = types.intern_index(IndexExpr::Literal(sliced_width));
    let vec_out_ty = types.intern(Type::Vector(f32_ty, width_out));
    let int_ty = types.primitive(Primitive::Int);

    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);

    let span = Span::default();
    let float_lit = |id: u32, value: f64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(f32_ty),
        span,
    };
    let object = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(float_lit(10, 1.0)),
            HirArrayElement::Expr(float_lit(11, 2.0)),
            HirArrayElement::Expr(float_lit(12, 3.0)),
            HirArrayElement::Expr(float_lit(13, 4.0)),
        ]),
        ty: Some(vec4_ty),
        span,
    };
    let int_lit = |id: u32, value: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(int_ty),
        span,
    };
    let index = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Range {
            start: Box::new(int_lit(3, start)),
            end: Box::new(int_lit(4, end)),
            step: step.map(|s| Box::new(int_lit(5, s))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind,
            descending: false,
            implied_start: false,
        },
        ty: None,
        span,
    };
    let access = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Index(Box::new(object), Box::new(index)),
        ty: Some(vec_out_ty),
        span,
    };

    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    emitter.expr(&access).expect("vector slice emits");
    writer.finish()
}

#[test]
fn vector_range_bracket_exclusive_emits_fixed_lane_array() {
    let code = emit_vector_slice(0, 2, None, HirRangeKind::Exclusive, 2);
    assert_eq!(
        code,
        "{ let v0 = &(vec![1.0, 2.0, 3.0, 4.0]); [v0[0], v0[1]] }"
    );
}

#[test]
fn vector_range_bracket_inclusive_stepped_emits_fixed_lane_array() {
    let code = emit_vector_slice(1, 3, Some(2), HirRangeKind::Inclusive, 2);
    assert_eq!(
        code,
        "{ let v0 = &(vec![1.0, 2.0, 3.0, 4.0]); [v0[1], v0[3]] }"
    );
}

#[test]
fn vector_range_bracket_empty_emits_empty_array() {
    let code = emit_vector_slice(2, 2, None, HirRangeKind::Exclusive, 0);
    assert_eq!(code, "{ let v0 = &(vec![1.0, 2.0, 3.0, 4.0]); [] }");
}
