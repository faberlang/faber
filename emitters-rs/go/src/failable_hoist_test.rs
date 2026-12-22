//! Emit tests for failable plumbing in Go (go-failprint, go-docatch).
//!
//! A failable call nested in a statement's expression is hoisted into its own
//! `vN, rN := call` statement with the early return, so the
//! expression names a single value; positions that cannot be hoisted without
//! changing behavior fail closed under a named diagnostic. A guarded `redde`
//! inside `fac { }` returns only when the body succeeds.

use crate::GoCodegen;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, FailableFacts, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirModule,
    HirRangeKind, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeId, TypeTable};

const RISKY: DefId = DefId(50);
const CALLER: DefId = DefId(51);
const PLAIN: DefId = DefId(52);

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn int_lit(id: u32, types: &TypeTable) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Literal(HirLiteral::Int(1)),
        types.primitive(Primitive::Int),
    )
}

fn call(id: u32, callee: DefId, types: &TypeTable) -> HirExpression {
    let number = types.primitive(Primitive::Int);
    expr(
        id,
        HirExpressionKind::Call(
            Box::new(expr(id + 1, HirExpressionKind::Path(callee), number)),
            Vec::new(),
            Vec::new(),
            None,
        ),
        number,
    )
}

fn format_of(
    interner: &mut Interner,
    id: u32,
    args: Vec<HirExpression>,
    types: &TypeTable,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr(
            id + 1,
            HirExpressionKind::FormatCall(interner.intern(&"§".repeat(args.len())), args),
            types.primitive(Primitive::None),
        )),
        span: span(),
    }
}

fn redde(id: u32, value: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Return(Some(value)),
        span: span(),
    }
}

fn function(
    interner: &mut Interner,
    def_id: DefId,
    name: &str,
    ret_ty: TypeId,
    body: Vec<HirStatement>,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: interner.intern(name),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(HirBlock::simple(body, None, span())),
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })),
        span: span(),
    }
}

/// Emit a program with a failable `risky`, a plain `plain`, and a failable
/// `caller` whose body is `statements`.
fn emit(statements: Vec<HirStatement>, interner: &mut Interner) -> Result<String, CodegenError> {
    let types = TypeTable::new();
    emit_with_types(statements, &types, interner)
}

fn emit_with_types(
    statements: Vec<HirStatement>,
    types: &TypeTable,
    interner: &mut Interner,
) -> Result<String, CodegenError> {
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let hir = HirModule {
        items: vec![
            function(
                interner,
                RISKY,
                "risky",
                number,
                vec![redde(10, int_lit(11, types))],
            ),
            function(
                interner,
                PLAIN,
                "plain",
                number,
                vec![redde(12, int_lit(13, types))],
            ),
            function(interner, CALLER, "caller", number, statements),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = GoCodegen::new(&hir, types, interner);
    let mut facts = FailableFacts::default();
    facts.failable.insert(RISKY);
    facts.failable.insert(CALLER);
    facts.err_tys.insert(RISKY, text);
    facts.err_tys.insert(CALLER, text);
    codegen.set_failable_facts(&facts);
    codegen
        .generate(&hir, types, interner)
        .map(|output| output.code)
}

fn issue_of(err: &CodegenError) -> &str {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map_or("", |arg| arg.value.as_str())
}

#[test]
fn failable_call_after_an_effect_fails_closed() {
    // `print plain(), risky()`: hoisting `risky()` would run it before the
    // earlier `plain()` call.
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let statements = vec![format_of(
        &mut interner,
        20,
        vec![call(22, PLAIN, &types), call(24, RISKY, &types)],
        &types,
    )];
    let err = emit(statements, &mut interner).expect_err("must fail closed");
    assert_eq!(
        issue_of(&err),
        "go_failable_call_order_unsupported_not_yet",
        "{err:?}"
    );
}

#[test]
fn failable_range_bounds_in_reduction_are_hoisted_in_order() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let opt_number = types.option(number);
    let binder = (DefId(60), interner.intern("k"));
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(call(31, RISKY, &types)),
            end: Box::new(call(33, RISKY, &types)),
            step: Some(Box::new(int_lit(35, &types))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let reduction = expr(
        36,
        HirExpressionKind::Reduction {
            prelude: Vec::new(),
            raw_binding: None,
            op: HirReductionOp::Max,
            source: Box::new(range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binder),
            filter: None,
            body: Some(HirBlock::simple(
                vec![redde(
                    37,
                    expr(38, HirExpressionKind::Path(binder.0), number),
                )],
                None,
                span(),
            )),
            identity: None,
            mutable: false,
        },
        opt_number,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![reduction], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner).expect("range bounds must hoist");
    assert_eq!(
        code.matches(":= risky()").count(),
        2,
        "expected both bounds hoisted before reduction:\n{code}"
    );
}

#[test]
fn failable_range_bound_after_effectful_bound_preserves_order() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let opt_number = types.option(number);
    let binder = (DefId(60), interner.intern("k"));
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(call(31, PLAIN, &types)),
            end: Box::new(call(33, RISKY, &types)),
            step: Some(Box::new(int_lit(35, &types))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let reduction = expr(
        36,
        HirExpressionKind::Reduction {
            prelude: Vec::new(),
            raw_binding: None,
            op: HirReductionOp::Max,
            source: Box::new(range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binder),
            filter: None,
            body: Some(HirBlock::simple(
                vec![redde(
                    37,
                    expr(38, HirExpressionKind::Path(binder.0), number),
                )],
                None,
                span(),
            )),
            identity: None,
            mutable: false,
        },
        opt_number,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![reduction], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("earlier effectful bound must materialize before failable bound");
    let plain_pos = code
        .find("= plain()")
        .expect("expected materialized plain() bound");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() bound");
    assert!(
        plain_pos < risky_pos,
        "expected plain() materialized before risky():\n{code}"
    );
}

#[test]
fn failable_copy_into_source_is_hoisted() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list_ty = types.array(number);
    let target_def = DefId(61);
    let copy_stmt = HirStatement {
        id: HirId(20),
        kind: HirStatementKind::Expr(expr(
            21,
            HirExpressionKind::CopyInto {
                target: Box::new(expr(22, HirExpressionKind::Path(target_def), list_ty)),
                value: Box::new(call(23, RISKY, &types)),
            },
            types.primitive(Primitive::None),
        )),
        span: span(),
    };
    let statements = vec![copy_stmt, redde(30, int_lit(31, &types))];
    let code =
        emit_with_types(statements, &types, &mut interner).expect("copy-into source must hoist");
    let target_pos = code
        .find("[]int = ")
        .expect("expected snapshotted copy-into target");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted failable source call");
    assert!(
        target_pos < risky_pos,
        "expected target snapshotted before risky():\n{code}"
    );
    assert!(
        code.contains("copy("),
        "expected copy-into emission:\n{code}"
    );
}

#[test]
fn failable_range_bound_snapshots_earlier_variable_read() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let opt_number = types.option(number);
    let start_var = DefId(62);
    let binder = (DefId(60), interner.intern("k"));
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(expr(31, HirExpressionKind::Path(start_var), number)),
            end: Box::new(call(33, RISKY, &types)),
            step: Some(Box::new(int_lit(35, &types))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let reduction = expr(
        36,
        HirExpressionKind::Reduction {
            prelude: Vec::new(),
            raw_binding: None,
            op: HirReductionOp::Max,
            source: Box::new(range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binder),
            filter: None,
            body: Some(HirBlock::simple(
                vec![redde(
                    37,
                    expr(38, HirExpressionKind::Path(binder.0), number),
                )],
                None,
                span(),
            )),
            identity: None,
            mutable: false,
        },
        opt_number,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![reduction], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("earlier variable bound must snapshot before failable bound");
    let snap_pos = code
        .find("int = ")
        .expect("expected snapshotted start variable");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() bound");
    assert!(
        snap_pos < risky_pos,
        "expected start variable snapshotted before risky():\n{code}"
    );
}

#[test]
fn failable_range_bound_after_enclosing_variable_read_preserves_order() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let tuple_ty = types.tuple(vec![number, range_ty]);
    let x_var = DefId(63);
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(int_lit(31, &types)),
            end: Box::new(call(33, RISKY, &types)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let tuple = expr(
        35,
        HirExpressionKind::Tuple(
            vec![expr(36, HirExpressionKind::Path(x_var), number), range],
            None,
        ),
        tuple_ty,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![tuple], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("enclosing variable read must snapshot before failable range bound");
    let snap_pos = code
        .find("int = ")
        .expect("expected snapshotted enclosing variable");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() bound");
    assert!(
        snap_pos < risky_pos,
        "expected enclosing variable snapshotted before risky():\n{code}"
    );
}

#[test]
fn failable_range_bound_snapshots_variable_read_within_expression() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let opt_number = types.option(number);
    let x_var = DefId(64);
    let binder = (DefId(60), interner.intern("k"));
    let sum = expr(
        32,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(expr(33, HirExpressionKind::Path(x_var), number)),
            Box::new(call(34, RISKY, &types)),
        ),
        number,
    );
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(int_lit(31, &types)),
            end: Box::new(sum),
            step: Some(Box::new(int_lit(36, &types))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let reduction = expr(
        37,
        HirExpressionKind::Reduction {
            prelude: Vec::new(),
            raw_binding: None,
            op: HirReductionOp::Max,
            source: Box::new(range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binder),
            filter: None,
            body: Some(HirBlock::simple(
                vec![redde(
                    38,
                    expr(39, HirExpressionKind::Path(binder.0), number),
                )],
                None,
                span(),
            )),
            identity: None,
            mutable: false,
        },
        opt_number,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![reduction], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("variable read inside binary bound must snapshot before risky()");
    let snap_pos = code
        .find("= rt.InfI(")
        .unwrap_or_else(|| panic!("expected snapshotted variable read:\n{code}"));
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() call");
    assert!(
        snap_pos < risky_pos,
        "expected variable read snapshotted before risky():\n{code}"
    );
}

#[test]
fn failable_range_bound_after_enclosing_effectful_call_preserves_order() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let tuple_ty = types.tuple(vec![number, range_ty]);
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(int_lit(31, &types)),
            end: Box::new(call(33, RISKY, &types)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let tuple = expr(
        35,
        HirExpressionKind::Tuple(vec![call(36, PLAIN, &types), range], None),
        tuple_ty,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![tuple], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("enclosing effectful call must materialize before failable range bound");
    let plain_pos = code
        .find("= plain()")
        .expect("expected materialized plain() call");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() bound");
    assert!(
        plain_pos < risky_pos,
        "expected plain() materialized before risky():\n{code}"
    );
}

#[test]
fn failable_range_bound_snapshots_variable_before_hoistable_conversion() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let range_ty = types.intervallum(number);
    let opt_number = types.option(number);
    let x_var = DefId(65);
    let text_var = DefId(66);
    let binder = (DefId(60), interner.intern("k"));
    let parsed_end = expr(
        32,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(expr(33, HirExpressionKind::Path(text_var), text)),
            target: HirConversionTarget::Type(number),
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        number,
    );
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(expr(31, HirExpressionKind::Path(x_var), number)),
            end: Box::new(parsed_end),
            step: Some(Box::new(int_lit(35, &types))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let reduction = expr(
        37,
        HirExpressionKind::Reduction {
            prelude: Vec::new(),
            raw_binding: None,
            op: HirReductionOp::Max,
            source: Box::new(range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binder),
            filter: None,
            body: Some(HirBlock::simple(
                vec![redde(
                    38,
                    expr(39, HirExpressionKind::Path(binder.0), number),
                )],
                None,
                span(),
            )),
            identity: None,
            mutable: false,
        },
        opt_number,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![reduction], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("variable read must snapshot before hoistable conversion");
    let snap_pos = code
        .find("int = ")
        .expect("expected snapshotted start variable");
    let conv_pos = code
        .find("strconv.Atoi(")
        .expect("expected hoisted parse conversion");
    assert!(
        snap_pos < conv_pos,
        "expected start variable snapshotted before hoisted conversion:\n{code}"
    );
}

#[test]
fn failable_method_call_snapshots_receiver_before_failable_arg() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let recv_var = DefId(67);
    let foo = interner.intern("foo");
    let method_call = expr(
        30,
        HirExpressionKind::MethodCall(
            Box::new(expr(31, HirExpressionKind::Path(recv_var), number)),
            foo,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                expr: call(32, RISKY, &types),
                spread: false,
                marker: None,
                span: span(),
            }],
            None,
        ),
        number,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![method_call], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("method receiver must snapshot before failable argument");
    let snap_pos = code
        .find("int = ")
        .expect("expected snapshotted method receiver");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() argument");
    assert!(
        snap_pos < risky_pos,
        "expected method receiver snapshotted before risky():\n{code}"
    );
}

#[test]
fn failable_scribe_materializes_earlier_effectful_call_before_range_reduction() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let opt_number = types.option(number);
    let binder = (DefId(60), interner.intern("k"));
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(int_lit(31, &types)),
            end: Box::new(call(33, RISKY, &types)),
            step: Some(Box::new(int_lit(35, &types))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let reduction = expr(
        37,
        HirExpressionKind::Reduction {
            prelude: Vec::new(),
            raw_binding: None,
            op: HirReductionOp::Max,
            source: Box::new(range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binder),
            filter: None,
            body: Some(HirBlock::simple(
                vec![redde(
                    38,
                    expr(39, HirExpressionKind::Path(binder.0), number),
                )],
                None,
                span(),
            )),
            identity: None,
            mutable: false,
        },
        opt_number,
    );
    let statements = vec![
        format_of(
            &mut interner,
            20,
            vec![call(25, PLAIN, &types), reduction],
            &types,
        ),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("scribe earlier effectful call must materialize before range reduction");
    let plain_pos = code
        .find("= plain()")
        .expect("expected materialized plain() operand");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() bound");
    assert!(
        plain_pos < risky_pos,
        "expected plain() materialized before risky():\n{code}"
    );
}

#[test]
fn failable_scribe_snapshots_exact_arithmetic_before_range_reduction() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(number);
    let opt_number = types.option(number);
    let binder = (DefId(60), interner.intern("k"));
    let exact_sum = expr(
        26,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(call(27, PLAIN, &types)),
            Box::new(int_lit(29, &types)),
        ),
        number,
    );
    let range = expr(
        30,
        HirExpressionKind::Range {
            start: Box::new(int_lit(31, &types)),
            end: Box::new(call(33, RISKY, &types)),
            step: Some(Box::new(int_lit(35, &types))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
            descending: false,
        },
        range_ty,
    );
    let reduction = expr(
        37,
        HirExpressionKind::Reduction {
            prelude: Vec::new(),
            raw_binding: None,
            op: HirReductionOp::Sum,
            source: Box::new(range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binder),
            filter: None,
            body: Some(HirBlock::simple(
                vec![redde(
                    38,
                    expr(39, HirExpressionKind::Path(binder.0), number),
                )],
                None,
                span(),
            )),
            identity: None,
            mutable: false,
        },
        opt_number,
    );
    let statements = vec![
        format_of(&mut interner, 20, vec![exact_sum, reduction], &types),
        redde(40, int_lit(41, &types)),
    ];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("exact arithmetic scribe operand must snapshot before range reduction");
    let caller_body = code
        .split("func caller()")
        .nth(1)
        .expect("expected caller function");
    assert_eq!(
        caller_body.matches("plain()").count(),
        1,
        "expected plain() evaluated only once:\n{code}"
    );
    let snap_decl = caller_body
        .lines()
        .find(|line| line.contains("plain()"))
        .expect("expected snapshot declaration for plain() + 1");
    assert!(
        snap_decl.contains("rt.ExactX = rt.ExactAdd(") && !snap_decl.contains("ExactStore"),
        "expected exact intermediate snapshot without premature store:\n{code}"
    );
    let snap_name = snap_decl
        .trim_start()
        .strip_prefix("var ")
        .and_then(|rest| rest.split_whitespace().next())
        .expect("expected snapshot variable name");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() bound");
    let snap_pos = code
        .find(snap_decl)
        .expect("expected snapshot declaration position");
    assert!(
        snap_pos < risky_pos,
        "expected exact arithmetic snapshotted before risky():\n{code}"
    );
    let println_line = code
        .lines()
        .find(|line| line.contains("fmt.Sprintf("))
        .expect("expected fmt.Sprintf call");
    assert!(
        println_line.contains(&format!("rt.ExactStr({snap_name})")),
        "expected fmt.Sprintf to format exact snapshot {snap_name} directly:\n{code}"
    );
}

#[test]
fn failable_binary_snapshots_exact_arithmetic_without_premature_narrowing() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let x_var = DefId(68);
    let lhs = expr(
        26,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(expr(27, HirExpressionKind::Path(x_var), number)),
            Box::new(int_lit(28, &types)),
        ),
        number,
    );
    let sub = expr(
        25,
        HirExpressionKind::Binary(
            HirBinOp::Sub,
            Box::new(lhs),
            Box::new(call(29, RISKY, &types)),
        ),
        number,
    );
    let statements = vec![redde(20, sub)];
    let code = emit_with_types(statements, &types, &mut interner)
        .expect("exact arithmetic lhs must snapshot as ExactX before risky()");
    let snap_decl = code
        .lines()
        .find(|line| line.contains("= rt.InfAdd("))
        .expect("expected wide exact snapshot declaration for x + 1");
    assert!(
        !snap_decl.contains("ExactStore") && !snap_decl.contains("InfStore"),
        "expected no premature store on intermediate snapshot:\n{code}"
    );
    let snap_name = snap_decl
        .trim_start()
        .strip_prefix("var ")
        .and_then(|rest| rest.split_whitespace().next())
        .expect("expected snapshot variable name");
    let risky_pos = code
        .find(":= risky()")
        .expect("expected hoisted risky() call");
    let snap_pos = code
        .find(snap_decl)
        .expect("expected snapshot declaration position");
    assert!(
        snap_pos < risky_pos,
        "expected exact snapshot before risky():\n{code}"
    );
    assert!(
        code.contains(&format!("rt.InfSub({snap_name},")),
        "expected InfSub to consume exact snapshot {snap_name} directly:\n{code}"
    );
}
