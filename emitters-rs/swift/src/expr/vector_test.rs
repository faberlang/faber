use super::super::generate_expr;
use crate::SwiftCodegen;
use crate::shape_boundary::axis_expr_for_type;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    DefId, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirParam,
    HirParamMode,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn test_codegen<'a>(table: &'a TypeTable, interner: &'a Interner) -> SwiftCodegen<'a> {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(Box::leak(Box::new(hir)), table, interner)
}

fn local_expr(id: u32, def: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn method_call(
    id: u32,
    receiver: HirExpression,
    method: &str,
    args: Vec<HirExpression>,
    result_ty: TypeId,
    interner: &mut Interner,
) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern(method),
            vec![],
            args.into_iter()
                .map(|expr| HirCallArg {
                    name: None,
                    marker: None,
                    expr,
                    spread: false,
                    span: Span::new(0, 0),
                })
                .collect(),
            None,
        ),
        ty: Some(result_ty),
        span: Span::new(0, 0),
    }
}

fn emit_expr(
    types: &TypeTable,
    interner: &Interner,
    def_names: &[(DefId, radix_lexer::Symbol)],
    expr: &HirExpression,
) -> Result<String, CodegenError> {
    let mut codegen = test_codegen(types, interner);
    for (def_id, name) in def_names {
        codegen.names.register_def(*def_id, *name);
    }
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, expr, &mut writer)?;
    Ok(writer.finish())
}

fn issue(err: &CodegenError) -> &str {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .expect("structured issue arg")
}

#[test]
fn vector_methods_lower_off_array_receivers() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_ty = types.primitive(Primitive::Int);
    let w3 = types.intern_index(IndexExpr::Literal(3));
    let w4 = types.intern_index(IndexExpr::Literal(4));
    let vec3 = types.intern(Type::Vector(f32_ty, w3));
    let vec4 = types.intern(Type::Vector(f32_ty, w4));
    let defs = [
        (DefId(1), interner.intern("l_a")),
        (DefId(2), interner.intern("l_b")),
    ];

    let dot_call = method_call(
        10,
        local_expr(11, 1, vec4),
        "dot",
        vec![local_expr(12, 2, vec4)],
        f32_ty,
        &mut interner,
    );
    // `dot` lowers through the glyph product, which owns the exact-integer
    // accumulator and the decimal refusal, so the call must not reach a
    // second vector-module lowering.
    let dot = emit_expr(&types, &interner, &defs, &dot_call).unwrap();
    assert!(
        dot.contains("let __left: [Float] = l_a")
            && dot.contains("__left[__i] * __right[__i]")
            && dot.contains("vector productum shape mismatch"),
        "{dot}"
    );

    let cross_call = method_call(
        20,
        local_expr(21, 1, vec3),
        "cross",
        vec![local_expr(22, 2, vec3)],
        vec3,
        &mut interner,
    );
    let cross = emit_expr(&types, &interner, &defs, &cross_call).unwrap();
    assert!(cross.contains("__left[1] * __right[2]"), "{cross}");

    for (method, op) in [
        ("addita", "+"),
        ("added", "+"),
        ("subtracta", "-"),
        ("subtrahe", "-"),
        ("subtracted", "-"),
        ("multiplicata", "*"),
        ("multiplica", "*"),
        ("multiplied", "*"),
        ("divisa", "/"),
        ("divida", "/"),
        ("divided", "/"),
    ] {
        let call = method_call(
            30,
            local_expr(31, 1, vec4),
            method,
            vec![local_expr(32, 2, vec4)],
            vec4,
            &mut interner,
        );
        let out = emit_expr(&types, &interner, &defs, &call).unwrap();
        assert!(
            out.contains(&format!("zip(__left, __right).map {{ $0 {op} $1 }}")),
            "{method}: {out}"
        );
    }

    for method in ["added", "subtracta", "unknown"] {
        let call = method_call(
            33,
            local_expr(34, 1, vec4),
            method,
            vec![],
            vec4,
            &mut interner,
        );
        let error = emit_expr(&types, &interner, &defs, &call).unwrap_err();
        assert_eq!(issue(&error), "swift_vector_method_unsupported_not_yet");
    }

    let coordinate_call = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::Field(Box::new(local_expr(41, 1, vec4)), interner.intern("wzyx")),
        ty: Some(vec4),
        span: Span::new(0, 0),
    };
    let coordinate = emit_expr(&types, &interner, &defs, &coordinate_call).unwrap();
    assert!(
        coordinate.contains("[__v[3], __v[2], __v[1], __v[0]]"),
        "{coordinate}"
    );

    let len_call = method_call(
        50,
        local_expr(51, 1, vec4),
        "longitudo",
        vec![],
        i64_ty,
        &mut interner,
    );
    let len = emit_expr(&types, &interner, &defs, &len_call).unwrap();
    assert_eq!(len, "l_a.count");
}

#[test]
fn vector_cross_and_coordinate_fail_closed_on_invalid_width() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let w4 = types.intern_index(IndexExpr::Literal(4));
    let vec4 = types.intern(Type::Vector(f32_ty, w4));
    let defs = [
        (DefId(1), interner.intern("l_a")),
        (DefId(2), interner.intern("l_b")),
    ];

    let cross_call = method_call(
        10,
        local_expr(11, 1, vec4),
        "cross",
        vec![local_expr(12, 2, vec4)],
        vec4,
        &mut interner,
    );
    let cross_err = emit_expr(&types, &interner, &defs, &cross_call).unwrap_err();
    assert_eq!(issue(&cross_err), "swift_vector_cross_requires_width_3");

    let coordinate_call = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::Field(Box::new(local_expr(41, 1, vec4)), interner.intern("xyzxy")),
        ty: Some(vec4),
        span: Span::new(0, 0),
    };
    let coordinate_err = emit_expr(&types, &interner, &defs, &coordinate_call).unwrap_err();
    assert_eq!(
        issue(&coordinate_err),
        "swift_vector_coordinate_width_mismatch"
    );
}

#[test]
fn vector_dot_refuses_decimal_off_array_receivers() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let d64_ty = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let w3 = types.intern_index(IndexExpr::Literal(3));
    let vec3 = types.intern(Type::Vector(d64_ty, w3));
    let defs = [
        (DefId(1), interner.intern("l_a")),
        (DefId(2), interner.intern("l_b")),
    ];
    let dot_call = method_call(
        10,
        local_expr(11, 1, vec3),
        "dot",
        vec![local_expr(12, 2, vec3)],
        d64_ty,
        &mut interner,
    );

    // The glyph product owns `dot`; a decimal element must be refused there, not
    // lowered as a plain float contraction by the vector module.
    let dot_err = emit_expr(&types, &interner, &defs, &dot_call).unwrap_err();
    assert_eq!(issue(&dot_err), "swift_glyph_decimal_unsupported_not_yet");
}

#[test]
fn predicate_twins_lower_to_all_satisfy_and_contains_where() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let list_ty = types.array(i64_ty);
    let defs = [(DefId(1), interner.intern("l_xs"))];
    let pred = HirExpression {
        id: HirId(12),
        kind: HirExpressionKind::Closure(
            vec![HirParam {
                def_id: DefId(2),
                name: interner.intern("d"),
                ty: i64_ty,
                mode: HirParamMode::Ref,
                optional: false,
                sponte: false,
                default: None,
                span: Span::new(0, 0),
            }],
            Some(bool_ty),
            None,
            Box::new(HirExpression {
                id: HirId(13),
                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ty: Some(bool_ty),
                span: Span::new(0, 0),
            }),
        ),
        ty: None,
        span: Span::new(0, 0),
    };

    let all_call = method_call(
        10,
        local_expr(11, 1, list_ty),
        "omnia",
        vec![pred.clone()],
        bool_ty,
        &mut interner,
    );
    let all = emit_expr(&types, &interner, &defs, &all_call).unwrap();
    assert!(all.contains("l_xs.allSatisfy {"), "{all}");

    let any_call = method_call(
        20,
        local_expr(21, 1, list_ty),
        "quilibet",
        vec![pred],
        bool_ty,
        &mut interner,
    );
    let any = emit_expr(&types, &interner, &defs, &any_call).unwrap();
    assert!(any.contains("l_xs.contains(where: {"), "{any}");
}

#[test]
fn vector_axis_extent_uses_count_while_tensor_uses_shape() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let n = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![n]));
    let vec_ty = types.intern(Type::Vector(f32_ty, n));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);

    assert_eq!(axis_expr_for_type("p_v", 0, vec_ty, &types), "p_v.count");
    assert_eq!(
        axis_expr_for_type("p_t", 0, tensor_ty, &types),
        "p_t.shape[0]"
    );
}
