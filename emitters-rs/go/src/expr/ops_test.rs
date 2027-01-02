use super::*;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirId, HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeId;

fn span() -> Span {
    Span::new(0, 1)
}

fn codegen_with_binding<'a>(
    types: &'a TypeTable,
    interner: &'a Interner,
    name: radix_lexer::Symbol,
    def_id: DefId,
    ty: TypeId,
) -> GoCodegen<'a> {
    let local = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    GoCodegen::new(hir, types, interner)
}

fn within_operands(
    types: &mut TypeTable,
    kind: radix_hir::HirRangeKind,
) -> (HirExpression, HirExpression, TypeId) {
    let number = types.primitive(Primitive::Int);
    let bivalens = types.primitive(Primitive::Bool);
    let interval = types.intervallum(number);
    let literal = |id: u32, value: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(number),
        span: span(),
    };
    let lhs = HirExpression {
        id: HirId(60),
        kind: HirExpressionKind::Path(DefId(60)),
        ty: Some(number),
        span: span(),
    };
    let rhs = HirExpression {
        id: HirId(61),
        kind: HirExpressionKind::Range {
            start: Box::new(literal(62, 18)),
            end: Box::new(literal(63, 65)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind,
            implied_start: false,
            descending: false,
        },
        ty: Some(interval),
        span: span(),
    };
    (lhs, rhs, bivalens)
}

/// `within` keys on the right operand's type: a non-interval right operand
/// fails closed instead of reaching the `&&` operator table.
#[test]
fn within_non_interval_operand_fails_closed() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (lhs, mut rhs, bivalens) = within_operands(&mut types, radix_hir::HirRangeKind::Exclusive);
    rhs.ty = lhs.ty;
    let name = interner.intern("aetas");
    let codegen = codegen_with_binding(&types, &interner, name, DefId(60), lhs.ty.unwrap());
    let bin = HirExpression {
        id: HirId(65),
        kind: HirExpressionKind::Binary(
            HirBinOp::InRange,
            Box::new(lhs.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(bivalens),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    assert!(
        generate_binary_expr(&codegen, &bin, HirBinOp::InRange, &lhs, &rhs, &mut writer).is_err()
    );
}

#[test]
fn strip_spanning_parens_drops_only_a_pair_that_spans_the_text() {
    assert_eq!(strip_spanning_parens("(a == b)"), "a == b");
    assert_eq!(strip_spanning_parens("(f(x) < 0)"), "f(x) < 0");
    // Two groups: the outer characters are parentheses, but not one pair.
    assert_eq!(strip_spanning_parens("(a) + (b)"), "(a) + (b)");
    assert_eq!(strip_spanning_parens("a == b"), "a == b");
    assert_eq!(strip_spanning_parens("!(a == b)"), "!(a == b)");
    // Parentheses inside Go string and rune literals do not count.
    assert_eq!(strip_spanning_parens(r#"(s == ")(")"#), r#"s == ")(""#);
    assert_eq!(strip_spanning_parens(r#"(s == "\"")"#), r#"s == "\"""#);
    assert_eq!(strip_spanning_parens("(c == ')')"), "c == ')'");
    assert_eq!(
        strip_spanning_parens("(s == `)`) + (t)"),
        "(s == `)`) + (t)"
    );
}

/// The operands a position supplies its own parentheses for are emitted with
/// one pair, and the grouping of a mixed-precedence condition is unchanged.
#[test]
fn bare_operand_emits_one_pair_and_keeps_mixed_precedence() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let bivalens = types.primitive(Primitive::Bool);
    let a_def = DefId(41);
    let name = interner.intern("a");
    let codegen = codegen_with_binding(&types, &interner, name, a_def, number);
    let node = |id: u32, kind, ty| HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    };
    let a = node(42, HirExpressionKind::Path(a_def), number);
    let two = node(43, HirExpressionKind::Literal(HirLiteral::Int(2)), number);
    let eight = node(44, HirExpressionKind::Literal(HirLiteral::Int(8)), number);
    let sum = node(
        45,
        HirExpressionKind::Binary(HirBinOp::Add, Box::new(a.clone()), Box::new(two.clone())),
        number,
    );
    // `(a + 2) * 2 == 8`
    let product = node(
        46,
        HirExpressionKind::Binary(HirBinOp::Mul, Box::new(sum), Box::new(two)),
        number,
    );
    let cond = node(
        47,
        HirExpressionKind::Binary(HirBinOp::Eq, Box::new(product), Box::new(eight)),
        bivalens,
    );

    let mut bare = CodeWriter::new();
    generate_bare_operand(&codegen, &cond, &mut bare).expect("bare operand emits");
    let mut wrapped = CodeWriter::new();
    generate_expr(&codegen, &cond, &mut wrapped).expect("operand emits");
    let bare = bare.finish();
    let wrapped = wrapped.finish();
    assert_eq!(format!("({bare})"), wrapped, "only the outer pair differs");
    assert!(!bare.starts_with("(("), "{bare}");

    // The assertion and bivalens display positions: one pair, same grouping.
    let mut assertion = CodeWriter::new();
    super::control::generate_assert_expr(&codegen, &cond, None, &mut assertion)
        .expect("assert emits");
    assert_eq!(
        assertion.finish(),
        format!("func() {{ if !({bare}) {{ panic(rt.TrapAbort(\"assertion failed\")) }} }}()")
    );
    let mut display = CodeWriter::new();
    super::literal::generate_display_expr(&codegen, &cond, &mut display).expect("display emits");
    assert_eq!(display.finish(), format!("rt.DisplayVerum({bare})"));
}

#[test]
fn vector_comparison_emits_lane_wise_bool_carrier() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let vector = types.vector_with_width(element, dimension);
    let boolean = types.primitive(Primitive::Bool);
    let boolean_vector = types.vector_with_width(boolean, dimension);
    let def = DefId(210);
    let name = interner.intern("vector");
    let codegen = codegen_with_binding(&types, &interner, name, def, vector);
    let operand = HirExpression {
        id: HirId(211),
        kind: HirExpressionKind::Path(def),
        ty: Some(vector),
        span: span(),
    };
    let expr = HirExpression {
        id: HirId(212),
        kind: HirExpressionKind::Binary(
            HirBinOp::Lt,
            Box::new(operand.clone()),
            Box::new(operand.clone()),
        ),
        ty: Some(boolean_vector),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_binary_expr(
        &codegen,
        &expr,
        HirBinOp::Lt,
        &operand,
        &operand,
        &mut writer,
    )
    .expect("Go vector comparisons lower lane by lane");
    let emitted = writer.finish();
    assert!(emitted.contains("left := l_vector.AdLista()"), "{emitted}");
    assert!(emitted.contains("out[i] = left[i] < right[i]"), "{emitted}");
    assert!(
        emitted.contains("rt.VectorFromList[bool](out, width)"),
        "{emitted}"
    );
}

#[test]
fn unsupported_tensor_fuzzy_lift_refuses_with_the_emitter_issue() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let boolean = types.primitive(Primitive::Bool);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let boolean_tensor = types.tensor_with_shape(boolean, shape);
    let def = DefId(213);
    let name = interner.intern("tensor");
    let codegen = codegen_with_binding(&types, &interner, name, def, tensor);
    let operand = HirExpression {
        id: HirId(214),
        kind: HirExpressionKind::Path(def),
        ty: Some(tensor),
        span: span(),
    };
    let expr = HirExpression {
        id: HirId(215),
        kind: HirExpressionKind::Binary(
            HirBinOp::FuzzyEq,
            Box::new(operand.clone()),
            Box::new(operand.clone()),
        ),
        ty: Some(boolean_tensor),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    let error = generate_binary_expr(
        &codegen,
        &expr,
        HirBinOp::FuzzyEq,
        &operand,
        &operand,
        &mut writer,
    )
    .expect_err("the Go emitter must refuse unsupported tensor fuzzy lifts");
    assert!(
        error.args.iter().any(|arg| {
            arg.name == "issue"
                && arg.value
                    == radix_codegen_shared::not_yet_issue(
                        radix_codegen_shared::tensor_lift_gate::ISSUE,
                    )
        }),
        "unexpected diagnostic: {error:?}"
    );
    assert!(writer.finish().is_empty(), "refusal wrote partial output");
}

/// Integer true division by a scalar zero checks the divisor before the float
/// quotient, so the generated program takes the runner's trap rather than
/// producing an IEEE infinity.
#[test]
fn ordinary_tensor_hadamard_division_stays_refused() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let left_def = DefId(301);
    let right_def = DefId(302);
    let left_name = interner.intern("left");
    let codegen = codegen_with_binding(&types, &interner, left_name, left_def, tensor);
    let path = |id, def| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def),
        ty: Some(tensor),
        span: span(),
    };
    let lhs = path(303, left_def);
    let rhs = path(304, right_def);
    let expr = HirExpression {
        id: HirId(305),
        kind: HirExpressionKind::Binary(
            HirBinOp::HadamardDiv,
            Box::new(lhs.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(tensor),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    let error = generate_binary_expr(
        &codegen,
        &expr,
        HirBinOp::HadamardDiv,
        &lhs,
        &rhs,
        &mut writer,
    )
    .expect_err("an authored tensor Hadamard division has no Go lowering");
    assert!(
        error.args.iter().any(|arg| {
            arg.name == "issue"
                && arg.value
                    == radix_codegen_shared::not_yet_issue(
                        radix_codegen_shared::tensor_lift_gate::ISSUE,
                    )
        }),
        "unexpected diagnostic: {error:?}"
    );
    assert!(writer.finish().is_empty(), "refusal wrote partial output");
}

#[test]
fn integer_vector_true_division_checks_a_scalar_zero_divisor() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let result_element = types.primitive(Primitive::Float);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let vector = types.vector_with_width(element, dimension);
    let result = types.vector_with_width(result_element, dimension);
    let def = DefId(310);
    let name = interner.intern("v");
    let codegen = codegen_with_binding(&types, &interner, name, def, vector);
    let lhs = HirExpression {
        id: HirId(311),
        kind: HirExpressionKind::Path(def),
        ty: Some(vector),
        span: span(),
    };
    let zero = HirExpression {
        id: HirId(312),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: None,
        span: span(),
    };
    let expr = HirExpression {
        id: HirId(313),
        kind: HirExpressionKind::Binary(
            HirBinOp::TrueDiv,
            Box::new(lhs.clone()),
            Box::new(zero.clone()),
        ),
        ty: Some(result),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_binary_expr(&codegen, &expr, HirBinOp::TrueDiv, &lhs, &zero, &mut writer)
        .expect("integer true division emits");
    let text = writer.finish();
    assert!(
        text.contains("panic(rt.TrapFail(\"integer division failed\"))"),
        "missing divisor trap: {text}"
    );
}

/// A tensor element conversion that narrows its lanes checks each value
/// before the element cast, the store law the vector lane path already applies.
#[test]
fn tensor_narrowing_conversion_checks_each_lane_before_the_cast() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let i8_element = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let i16_element = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I16);
    let def = DefId(320);
    let name = interner.intern("t");
    let codegen = codegen_with_binding(&types, &interner, name, def, i16_element);
    let mut writer = CodeWriter::new();
    crate::expr::convert::generate_typed_value_conversion(
        &codegen,
        "value",
        i16_element,
        i8_element,
        &mut writer,
    )
    .expect("narrowing tensor conversion emits");
    let text = writer.finish();
    assert!(
        text.contains("does not fit in `i8`"),
        "missing lane store check: {text}"
    );
}

#[test]
fn range_value_implied_tag_and_step_guard_are_emitted() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let interval = types.intervallum(number);
    let name = interner.intern("bound");
    let codegen = codegen_with_binding(&types, &interner, name, DefId(60), number);
    let literal = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(number),
        span: span(),
    };
    let start = literal(1, 0);
    let end = literal(2, 0);
    let step = literal(3, 0);
    let range = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Range {
            start: Box::new(start.clone()),
            end: Box::new(end.clone()),
            step: Some(Box::new(step.clone())),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: radix_hir::HirRangeKind::Exclusive,
            implied_start: true,
            descending: false,
        },
        ty: Some(interval),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    super::control::generate_range_expr(
        &codegen,
        &range,
        &start,
        &end,
        Some(&step),
        radix_hir::HirRangeKind::Exclusive,
        &mut writer,
    )
    .unwrap();
    let code = writer.finish();
    assert!(code.contains("if rangeStep <= 0"), "{code}");
    assert!(code.contains("range step must be positive"), "{code}");
    assert!(
        code.contains("rangeStart, rangeEnd, 2, int(rangeStep)"),
        "{code}"
    );
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../target/go-range-value-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create Go test directory");
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("runtime")
        .canonicalize()
        .expect("runtime path");
    std::fs::write(
        dir.join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .expect("write go.mod");
    std::fs::write(
        dir.join("main.go"),
        format!("package main\nimport rt \"faber/rt\"\nfunc main() {{ _ = {code} }}\n"),
    )
    .expect("write Go test");
    let output = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .expect("run Go test");
    let _ = std::fs::remove_dir_all(dir);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("range step must be positive"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn stored_intervallum_itera_walks_cursor_including_max_bound() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let interval = types.intervallum(number);
    let name = interner.intern("r");
    let codegen = codegen_with_binding(&types, &interner, name, DefId(61), interval);
    let range_path = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(61)),
        ty: Some(interval),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    let prelude = super::control::write_intervallum_cursor_header(
        &codegen,
        DefId(62),
        &range_path,
        false,
        &mut writer,
    )
    .unwrap();
    let header = writer.finish();
    assert!(!header.contains("AdLista"), "{header}");
    assert!(header.contains("(l_r).Itera()"), "{header}");
    assert!(header.contains(".Habet()"), "{header}");
    assert!(header.contains(".Perge()"), "{header}");
    assert_eq!(prelude, "");

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../target/go-range-cursor-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create Go test directory");
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("runtime")
        .canonicalize()
        .expect("runtime path");
    std::fs::write(
        dir.join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .expect("write go.mod");
    std::fs::write(
        dir.join("main.go"),
        format!(
            "package main\nimport (\n\t\"os\"\n\trt \"faber/rt\"\n)\nfunc main() {{\n\tl_r := rt.IntervallumValue(0, int(^uint(0)>>1), 1)\n\tseen := false\n\t{header}{{\n\t\tseen = true\n\t\tbreak\n\t}}\n\tif !seen {{\n\t\tos.Exit(1)\n\t}}\n}}\n"
        ),
    )
    .expect("write Go test");
    let output = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .expect("run Go test");
    let _ = std::fs::remove_dir_all(dir);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `.eq` / `.neq` emit the runtime lane masks for vectors and tensors, and a
/// scalar peer is broadcast into the receiver carrier before the call.
#[test]
fn shaped_equality_masks_emit_exact_lane_masks() {
    let mut interner = Interner::new();
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");
    let t_sym = interner.intern("t");
    let u_sym = interner.intern("u");
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let bool_ty = types.primitive(Primitive::Bool);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let vector_ty = types.vector_with_width(f32_ty, dim);
    let bool_vector_ty = types.vector_with_width(bool_ty, dim);
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let bool_tensor_ty = types.tensor_with_shape(bool_ty, shape);
    let local = |id, def_id, name, ty| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                local(1, DefId(400), a_sym, vector_ty),
                local(2, DefId(401), b_sym, vector_ty),
                local(3, DefId(402), t_sym, tensor_ty),
                local(4, DefId(403), u_sym, tensor_ty),
            ],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let eq_sym = interner.intern("eq");
    let neq_sym = interner.intern("neq");
    let codegen = GoCodegen::new(hir, &types, &interner);
    let path = |id, def_id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def_id),
        ty: Some(ty),
        span: span(),
    };
    let a = path(10, DefId(400), vector_ty);
    let b = path(11, DefId(401), vector_ty);
    let t = path(12, DefId(402), tensor_ty);
    let u = path(13, DefId(403), tensor_ty);
    let two = HirExpression {
        id: HirId(14),
        kind: HirExpressionKind::Literal(HirLiteral::Float(2.0)),
        ty: Some(f32_ty),
        span: span(),
    };
    let emit = |receiver: &HirExpression,
                peer: &HirExpression,
                method: radix_lexer::Symbol,
                result_ty: TypeId| {
        let mut writer = CodeWriter::new();
        let arg = HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: peer.clone(),
            span: span(),
        };
        let call = super::super::call::MethodCall {
            method,
            type_args: &[],
            args: std::slice::from_ref(&arg),
            result_ty: Some(result_ty),
        };
        super::super::call::generate_method_call_expr(&codegen, receiver, &call, &mut writer)
            .expect("shaped equality mask emits");
        writer.finish()
    };
    let mask_call = |receiver: &HirExpression, peer: &HirExpression| HirExpression {
        id: HirId(15),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            eq_sym,
            vec![],
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: peer.clone(),
                span: span(),
            }],
            None,
        ),
        ty: Some(bool_vector_ty),
        span: span(),
    };
    let mask = mask_call(&a, &b);
    let select = HirExpression {
        id: HirId(16),
        kind: HirExpressionKind::If {
            cond: Box::new(mask.clone()),
            then_block: HirBlock::simple(vec![], Some(Box::new(two.clone())), span()),
            then_catch: None,
            else_block: Some(HirBlock::simple(vec![], Some(Box::new(a.clone())), span())),
        },
        ty: Some(vector_ty),
        span: span(),
    };
    let both = HirExpression {
        id: HirId(17),
        kind: HirExpressionKind::Binary(
            HirBinOp::And,
            Box::new(mask),
            Box::new(mask_call(&a, &two)),
        ),
        ty: Some(bool_vector_ty),
        span: span(),
    };
    let render = |expr: &HirExpression| {
        let mut writer = CodeWriter::new();
        super::super::generate_expr(&codegen, expr, &mut writer).expect("composition emits");
        writer.finish()
    };
    let select_go = render(&select);
    let both_go = render(&both);
    assert!(
        select_go.contains("mask := l_a.Eq(l_b).AdLista();"),
        "{select_go}"
    );
    assert!(
        both_go.contains("left := l_a.Eq(l_b).AdLista(); right := func()"),
        "{both_go}"
    );
    let vector_eq = emit(&a, &b, eq_sym, bool_vector_ty);
    let vector_neq = emit(&a, &b, neq_sym, bool_vector_ty);
    let tensor_eq = emit(&t, &u, eq_sym, bool_tensor_ty);
    let tensor_neq = emit(&t, &u, neq_sym, bool_tensor_ty);
    let tensor_scalar_eq = emit(&t, &two, eq_sym, bool_tensor_ty);
    let vector_scalar_neq = emit(&a, &two, neq_sym, bool_vector_ty);
    let effect_vector = vector_scalar_neq.replace("l_a", "nextVector()");
    let effect_tensor = tensor_scalar_eq.replace("l_t", "nextTensor()");
    assert_eq!(vector_eq, "l_a.Eq(l_b)");
    assert_eq!(vector_neq, "l_a.Neq(l_b)");
    assert_eq!(tensor_eq, "l_t.Eq(l_u)");
    assert_eq!(tensor_neq, "l_t.Neq(l_u)");
    assert!(
        tensor_scalar_eq.contains(
            "rt.TensorTensor[float32]{}.Crea(float32(2.0), faberReceiver.Magnitudines())"
        ),
        "{tensor_scalar_eq}"
    );

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../target/go-shaped-equality-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create Go test directory");
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("runtime")
        .canonicalize()
        .expect("runtime path");
    std::fs::write(
        dir.join("go.mod"),
        format!(
            "module test\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .expect("write go.mod");
    std::fs::write(
        dir.join("main.go"),
        format!(
            "package main\nimport (\n\t\"fmt\"\n\trt \"faber/rt\"\n)\nvar vectorCalls, tensorCalls int\nfunc nextVector() rt.VectorVector[float32] {{ vectorCalls++; return rt.VectorFromList([]float32{{1, 2, 3}}, 3) }}\nfunc nextTensor() rt.TensorTensor[float32] {{ tensorCalls++; return rt.TensorTensor[float32]{{}}.Strue([]float32{{1, 2, 3}}, []int{{3}}) }}\nfunc main() {{\n\tl_a := rt.VectorFromList([]float32{{1, 2, 3}}, 3)\n\tl_b := rt.VectorFromList([]float32{{2, 2, 3}}, 3)\n\tl_t := rt.TensorTensor[float32]{{}}.Strue([]float32{{1, 2, 3}}, []int{{3}})\n\tl_u := rt.TensorTensor[float32]{{}}.Strue([]float32{{2, 2, 3}}, []int{{3}})\n\tfmt.Println({select_go}.AdLista())\n\tfmt.Println({both_go}.AdLista())\n\tfmt.Println({vector_eq}.AdLista())\n\tfmt.Println({vector_neq}.AdLista())\n\tfmt.Println({tensor_eq}.Planata())\n\tfmt.Println({tensor_neq}.Planata())\n\tfmt.Println({tensor_scalar_eq}.Planata())\n\tfmt.Println({effect_vector}.AdLista(), vectorCalls)\n\tfmt.Println({effect_tensor}.Planata(), tensorCalls)\n}}\n"
        ),
    )
    .expect("write Go test");
    let output = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .expect("run Go test");
    let _ = std::fs::remove_dir_all(dir);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "[1 2 2]\n[false true false]\n[false true true]\n[true false false]\n[false true true]\n[true false false]\n[false true false]\n[true false true] 1\n[false true false] 1\n"
    );
}

/// `·` between two tensor operands lowers to `.Matmul(...)` instead of falling
/// through to the unsupported glyph-operator error.
#[test]
fn tensor_dot_lowers_to_matmul() {
    let mut interner = Interner::new();
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim, dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);

    let local_a = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(100),
            name: a_sym,
            ty: Some(tensor_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let local_b = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(101),
            name: b_sym,
            ty: Some(tensor_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local_a, local_b], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = GoCodegen::new(hir, &types, &interner);

    let lhs = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(100)),
        ty: Some(tensor_ty),
        span: span(),
    };
    let rhs = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Path(DefId(101)),
        ty: Some(tensor_ty),
        span: span(),
    };
    let expr = HirExpression {
        id: HirId(12),
        kind: HirExpressionKind::Binary(
            HirBinOp::Dot,
            Box::new(lhs.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(tensor_ty),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_binary_expr(&codegen, &expr, HirBinOp::Dot, &lhs, &rhs, &mut writer)
        .expect("tensor dot should lower to Matmul");
    let rendered = writer.finish();
    assert_eq!(rendered, "(l_a).Matmul(l_b)");
}

/// Widening a call operand in `·` evaluates the call expression once into a
/// local `src` binding before reading its shape and elements.
#[test]
fn tensor_dot_widened_call_operand_evaluates_once() {
    let mut interner = Interner::new();
    let fn_sym = interner.intern("next_tensor");
    let b_sym = interner.intern("b");
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim, dim]));
    let i8_tensor = types.tensor_with_shape(i8_ty, shape);
    let i32_tensor = types.tensor_with_shape(i32_ty, shape);

    let local_fn = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(200),
            name: fn_sym,
            ty: None,
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let local_b = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(201),
            name: b_sym,
            ty: Some(i32_tensor),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local_fn, local_b], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = GoCodegen::new(hir, &types, &interner);

    let callee = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(200)),
        ty: None,
        span: span(),
    };
    let lhs = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::new(), None),
        ty: Some(i8_tensor),
        span: span(),
    };
    let rhs = HirExpression {
        id: HirId(12),
        kind: HirExpressionKind::Path(DefId(201)),
        ty: Some(i32_tensor),
        span: span(),
    };
    let expr = HirExpression {
        id: HirId(13),
        kind: HirExpressionKind::Binary(
            HirBinOp::Dot,
            Box::new(lhs.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(i32_tensor),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_binary_expr(&codegen, &expr, HirBinOp::Dot, &lhs, &rhs, &mut writer)
        .expect("widened tensor dot should lower to Matmul");
    let rendered = writer.finish();
    assert_eq!(rendered.matches("l_next_tensor()").count(), 1, "{rendered}");
    assert!(rendered.contains("src := l_next_tensor()"), "{rendered}");
    assert!(rendered.contains("src.Magnitudines()"), "{rendered}");
    assert!(rendered.contains("src.Planata()"), "{rendered}");
}

#[test]
fn logical_lift_refusals_use_english_labels() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Bool);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let name = interner.intern("tensor");
    let def = DefId(800);
    let codegen = codegen_with_binding(&types, &interner, name, def, tensor);
    let operand = HirExpression {
        id: HirId(801),
        kind: HirExpressionKind::Path(def),
        ty: Some(tensor),
        span: span(),
    };
    let error = reject_unlowered_tensor_binary(&codegen, HirBinOp::Coalesce, &operand, &operand)
        .unwrap_err();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "op" && arg.value == "coalesce")
    );
    assert!(error.args.iter().any(|arg| arg.name == "issue"
        && arg.value
            == radix_codegen_shared::not_yet_issue(radix_codegen_shared::tensor_lift_gate::ISSUE)));
    for op in [HirBinOp::And, HirBinOp::Or, HirBinOp::Add] {
        assert!(reject_unlowered_tensor_binary(&codegen, op, &operand, &operand).is_ok());
    }
}

#[test]
fn tensor_logical_lift_emits_lane_masks_and_negation() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Bool);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let name = interner.intern("tensor");
    let def = DefId(802);
    let codegen = codegen_with_binding(&types, &interner, name, def, tensor);
    let operand = HirExpression {
        id: HirId(803),
        kind: HirExpressionKind::Path(def),
        ty: Some(tensor),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_unary_expr(&codegen, HirUnOp::Not, &operand, &mut writer)
        .expect("tensor not emits a lane map");
    assert_eq!(
        writer.finish(),
        "(l_tensor).Mappa(func(faberLane bool) bool { return !faberLane })"
    );
    let mut writer = CodeWriter::new();
    assert!(
        try_generate_shaped_arithmetic(
            &codegen,
            Some(tensor),
            HirBinOp::And,
            &operand,
            &operand,
            &mut writer,
        )
        .expect("tensor and emits")
    );
    let emitted = writer.finish();
    assert!(
        emitted.contains("out[i] = faberLeftData[i] && faberRightData[i]"),
        "{emitted}"
    );
    assert!(
        emitted.contains(".Strue(out, faberLeft.Magnitudines())"),
        "{emitted}"
    );
}

#[test]
fn tensor_scalar_ordering_keeps_the_written_direction() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let boolean = types.primitive(Primitive::Bool);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension]));
    let tensor = types.tensor_with_shape(element, shape);
    let bool_tensor = types.tensor_with_shape(boolean, shape);
    let name = interner.intern("tensor");
    let def = DefId(804);
    let codegen = codegen_with_binding(&types, &interner, name, def, tensor);
    let tensor_path = HirExpression {
        id: HirId(805),
        kind: HirExpressionKind::Path(def),
        ty: Some(tensor),
        span: span(),
    };
    let two = HirExpression {
        id: HirId(806),
        kind: HirExpressionKind::Literal(HirLiteral::Float(2.0)),
        ty: Some(element),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    assert!(
        try_generate_shaped_arithmetic(
            &codegen,
            Some(bool_tensor),
            HirBinOp::LtEq,
            &tensor_path,
            &two,
            &mut writer,
        )
        .expect("tensor scalar comparison emits")
    );
    let shaped_left = writer.finish();
    assert!(
        shaped_left.contains(".MinoraAequa(rt.TensorTensor[float32]{}.Crea(float32(2.0)"),
        "{shaped_left}"
    );
}

#[test]
fn counted_ranges_follow_hir_direction_and_preserve_endpoints() {
    use radix_hir::HirRangeKind::{Exclusive, Inclusive};
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let name = interner.intern("index");
    let codegen = codegen_with_binding(&types, &interner, name, DefId(60), number);
    let literal = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(number),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    writer.writeln("package main\nimport (\"fmt\"; rt \"faber/rt\")\nfunc main() {");
    for (low, high, kind, descending) in [
        (0, 8, Exclusive, false),
        (0, 8, Exclusive, true),
        (0, 8, Inclusive, true),
        (8, 0, Inclusive, false),
        (8, 0, Inclusive, true),
        (5, 5, Exclusive, true),
        (5, 5, Inclusive, true),
        (i32::MAX as u64, i32::MAX as u64, Inclusive, false),
    ] {
        super::control::generate_counted_range_loop(
            &codegen,
            super::control::CountedRangeLoop {
                def_id: DefId(60),
                start: &literal(1, low),
                end: &literal(2, high),
                step: Some(&literal(3, 3)),
                kind,
                implied_start: false,
                descending,
                cursor_name: Some("index"),
                mutable: false,
            },
            &mut writer,
            |writer| {
                writer.write("{ fmt.Println(index) }");
                Ok(())
            },
        )
        .unwrap();
        writer.newline();
    }
    writer.writeln("}");
    let dir = tempfile::tempdir().unwrap();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    std::fs::write(
        dir.path().join("go.mod"),
        format!(
            "module test\n\ngo 1.22\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    std::fs::write(dir.path().join("main.go"), writer.finish()).unwrap();
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.stdout, b"0\n3\n6\n7\n4\n1\n8\n5\n2\n5\n2147483647\n");
}

#[test]
fn reverse_membership_range_coerces_literal_probe_to_bound_carrier() {
    let mut interner = Interner::new();
    let lo_sym = interner.intern("lo");
    let hi_sym = interner.intern("hi");
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let i64_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let bool_ty = types.primitive(Primitive::Bool);
    let int_range_ty = types.intervallum(int_ty);
    let i64_range_ty = types.intervallum(i64_ty);
    let local = |id, def_id, name, ty| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                local(1, DefId(500), lo_sym, i64_ty),
                local(2, DefId(501), hi_sym, i64_ty),
            ],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = GoCodegen::new(hir, &types, &interner);

    let lo = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(500)),
        ty: Some(i64_ty),
        span: span(),
    };
    let hi = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Path(DefId(501)),
        ty: Some(i64_ty),
        span: span(),
    };
    let int_range = HirExpression {
        id: HirId(12),
        kind: HirExpressionKind::Range {
            start: Box::new(lo.clone()),
            end: Box::new(hi.clone()),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            implied_start: false,
            descending: false,
            kind: radix_hir::HirRangeKind::Exclusive,
        },
        ty: Some(int_range_ty),
        span: span(),
    };
    let i64_range = HirExpression {
        id: HirId(13),
        kind: HirExpressionKind::Range {
            start: Box::new(lo),
            end: Box::new(hi),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            implied_start: false,
            descending: false,
            kind: radix_hir::HirRangeKind::Exclusive,
        },
        ty: Some(i64_range_ty),
        span: span(),
    };
    let two = HirExpression {
        id: HirId(14),
        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
        ty: Some(int_ty),
        span: span(),
    };

    let mut w_int = CodeWriter::new();
    let expr_int = HirExpression {
        id: HirId(15),
        kind: HirExpressionKind::Binary(
            HirBinOp::Contains,
            Box::new(int_range.clone()),
            Box::new(two.clone()),
        ),
        ty: Some(bool_ty),
        span: span(),
    };
    generate_binary_expr(
        &codegen,
        &expr_int,
        HirBinOp::Contains,
        &int_range,
        &two,
        &mut w_int,
    )
    .expect("emit int range reverse containment");
    let emitted_int = w_int.finish();
    assert!(
        emitted_int.contains("IntervallumValue(int("),
        "{emitted_int}"
    );
    assert!(emitted_int.contains("; needle := 2;"), "{emitted_int}");

    let mut w_i64 = CodeWriter::new();
    let expr_i64 = HirExpression {
        id: HirId(16),
        kind: HirExpressionKind::Binary(
            HirBinOp::Contains,
            Box::new(i64_range.clone()),
            Box::new(two.clone()),
        ),
        ty: Some(bool_ty),
        span: span(),
    };
    generate_binary_expr(
        &codegen,
        &expr_i64,
        HirBinOp::Contains,
        &i64_range,
        &two,
        &mut w_i64,
    )
    .expect("emit i64 range reverse containment");
    let emitted_i64 = w_i64.finish();
    assert!(
        emitted_i64.contains("; needle := int64(2);"),
        "{emitted_i64}"
    );
}

#[test]
fn reverse_membership_list_preserves_place_pointer_and_computed_eval_order() {
    let mut interner = Interner::new();
    let xs_sym = interner.intern("xs");
    let bump_sym = interner.intern("bump");
    let get_sym = interner.intern("get_list");
    let mut types = TypeTable::new();
    let signed_ty = types.primitive(Primitive::Signed);
    let list_ty = types.array(signed_ty);
    let mut_list_ty = types.intern(radix_types::Type::Ref(
        radix_types::SemanticMutability::Mutable,
        list_ty,
    ));
    let bool_ty = types.primitive(Primitive::Bool);
    let bump_fn_ty = types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: vec![radix_types::ParamType {
            ty: mut_list_ty,
            mode: radix_types::SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        }],
        ret: signed_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let get_fn_ty = types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret: list_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let local = |id, def_id, name, ty, mutable| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: None,
            mutable,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                local(1, DefId(600), xs_sym, list_ty, true),
                local(2, DefId(601), bump_sym, bump_fn_ty, false),
                local(3, DefId(603), get_sym, get_fn_ty, false),
            ],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = GoCodegen::new(hir, &types, &interner);

    let xs_path = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Path(DefId(600)),
        ty: Some(list_ty),
        span: span(),
    };
    let bump_call = HirExpression {
        id: HirId(21),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(22),
                kind: HirExpressionKind::Path(DefId(601)),
                ty: Some(bump_fn_ty),
                span: span(),
            }),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: Some(radix_hir::HirArgMarker::Mut),
                expr: xs_path.clone(),
                span: span(),
            }],
            None,
        ),
        ty: Some(signed_ty),
        span: span(),
    };
    let aliased_expr = HirExpression {
        id: HirId(23),
        kind: HirExpressionKind::Binary(
            HirBinOp::Contains,
            Box::new(xs_path.clone()),
            Box::new(bump_call.clone()),
        ),
        ty: Some(bool_ty),
        span: span(),
    };
    let mut w_alias = CodeWriter::new();
    generate_binary_expr(
        &codegen,
        &aliased_expr,
        HirBinOp::Contains,
        &xs_path,
        &bump_call,
        &mut w_alias,
    )
    .expect("emit aliased reverse membership");
    let emitted_alias = w_alias.finish();
    assert!(emitted_alias.contains("haystack := &"), "{emitted_alias}");
    assert!(
        emitted_alias.contains("for _, item := range (*haystack)"),
        "{emitted_alias}"
    );
    let hs_pos = emitted_alias.find("haystack := &").unwrap();
    let needle_pos = emitted_alias.find("; needle := ").unwrap();
    assert!(hs_pos < needle_pos, "{emitted_alias}");

    let get_call = HirExpression {
        id: HirId(24),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(25),
                kind: HirExpressionKind::Path(DefId(603)),
                ty: Some(get_fn_ty),
                span: span(),
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(list_ty),
        span: span(),
    };
    let two = HirExpression {
        id: HirId(26),
        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
        ty: Some(signed_ty),
        span: span(),
    };
    let computed_expr = HirExpression {
        id: HirId(27),
        kind: HirExpressionKind::Binary(
            HirBinOp::Contains,
            Box::new(get_call.clone()),
            Box::new(two.clone()),
        ),
        ty: Some(bool_ty),
        span: span(),
    };
    let mut w_computed = CodeWriter::new();
    generate_binary_expr(
        &codegen,
        &computed_expr,
        HirBinOp::Contains,
        &get_call,
        &two,
        &mut w_computed,
    )
    .expect("emit computed reverse membership");
    let emitted_computed = w_computed.finish();
    assert!(
        !emitted_computed.contains("haystack := &"),
        "{emitted_computed}"
    );
    assert!(
        emitted_computed.contains("for _, item := range haystack"),
        "{emitted_computed}"
    );
    assert!(
        emitted_computed.contains("; needle := int64(2);"),
        "{emitted_computed}"
    );
}
