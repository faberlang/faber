//! `tabula`/`copia` type spellings, typed empties and keyed map literals for
//! the Python floor (VP1; campaign `hir-python-viable`).
//!
//! Faber semantics are the runner's: `tabula` keeps insertion order of first
//! insertion, `copia` iteration order is language-unspecified
//! (`radix-mir-interpreter/src/shuffle.rs`), so the carriers are Python `dict` and
//! `set`.

use crate::PythonCodegen;
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirModule,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{JsonMember, JsonValue};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn stmt(id: u32, kind: HirStatementKind) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind,
        span: span(),
    }
}

fn emit(hir: &HirModule, table: &TypeTable, interner: &Interner) -> Result<String, CodegenError> {
    PythonCodegen::new(hir, table, interner)
        .generate(hir, table, interner)
        .map(|output| output.code)
}

fn program_with_entry(statements: Vec<HirStatement>) -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(statements, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn local(def: u32, name: Symbol, ty: TypeId, init: Option<HirExpression>) -> HirLocal {
    HirLocal {
        def_id: DefId(def),
        name,
        ty: Some(ty),
        init,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    }
}

#[test]
fn set_and_map_of_decimals_carry_a_display_hint() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let textus = types.primitive(Primitive::String);
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let set_ty = types.intern(Type::Set(d64));
    let map_ty = types.intern(Type::Map(textus, d64));
    let hir = program_with_entry(vec![
        stmt(
            1,
            HirStatementKind::Local(local(
                21,
                interner.intern("ds"),
                set_ty,
                Some(expr(2, HirExpressionKind::Empty, Some(set_ty))),
            )),
        ),
        stmt(
            3,
            HirStatementKind::Local(local(
                22,
                interner.intern("dm"),
                map_ty,
                Some(expr(4, HirExpressionKind::Empty, Some(map_ty))),
            )),
        ),
        stmt(
            5,
            HirStatementKind::Expr(expr(
                6,
                HirExpressionKind::FormatCall(
                    interner.intern("§"),
                    vec![expr(7, HirExpressionKind::Path(DefId(21)), Some(set_ty))],
                ),
                None,
            )),
        ),
        stmt(
            8,
            HirStatementKind::Expr(expr(
                9,
                HirExpressionKind::FormatCall(
                    interner.intern("§"),
                    vec![expr(10, HirExpressionKind::Path(DefId(22)), Some(map_ty))],
                ),
                None,
            )),
        ),
    ]);
    let code = emit(&hir, &types, &interner).expect("decimal set/map format emits");
    assert!(
        code.contains("_faber_show(l_ds, False, (\"l\", (\"d\",)))"),
        "{code}"
    );
    assert!(
        code.contains("_faber_show(l_dm, False, (\"m\", (\"d\",)))"),
        "{code}"
    );
}

/// A string map value's interned symbol is the raw source text, so its escapes
/// must be decoded once before `python_string` re-escapes for Python.
#[test]
fn json_map_string_value_decodes_escapes_once() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let textus = types.primitive(Primitive::String);
    let map_ty = types.intern(Type::Map(textus, textus));
    let member = JsonMember {
        key_span: span(),
        key: interner.intern("k"),
        value: JsonValue::String(interner.intern("x\\ty")),
    };
    let literal = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::JsonValue(JsonValue::Object(vec![member]))),
        Some(map_ty),
    );
    let hir = program_with_entry(vec![stmt(
        1,
        HirStatementKind::Local(local(21, interner.intern("m"), map_ty, Some(literal))),
    )]);
    let code = emit(&hir, &types, &interner).expect("map literal emits");
    assert!(code.contains(r#"l_m = {"k": "x\ty"}"#), "{code}");
    assert!(!code.contains(r"\\t"), "{code}");
}

/// A member key's interned symbol is the raw source text, so the emitted key
/// must match the decoded key a `m["a\nb"]` lookup uses.
#[test]
fn json_map_key_decodes_escapes_once() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let textus = types.primitive(Primitive::String);
    let map_ty = types.intern(Type::Map(textus, numerus));
    let member = JsonMember {
        key_span: span(),
        key: interner.intern("a\\nb"),
        value: JsonValue::Int(1),
    };
    let literal = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::JsonValue(JsonValue::Object(vec![member]))),
        Some(map_ty),
    );
    let hir = program_with_entry(vec![stmt(
        1,
        HirStatementKind::Local(local(21, interner.intern("m"), map_ty, Some(literal))),
    )]);
    let code = emit(&hir, &types, &interner).expect("map literal emits");
    assert!(code.contains(r#"l_m = {"a\nb": 1}"#), "{code}");
    assert!(!code.contains(r"\\n"), "{code}");
}

/// Nested array and object string leaves decode their raw source escapes too,
/// including `\"`, `\\` and `\u{...}`.
#[test]
fn json_map_nested_string_leaves_decode_escapes() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let textus = types.primitive(Primitive::String);
    let map_ty = types.intern(Type::Map(textus, numerus));
    let nested = JsonValue::Object(vec![JsonMember {
        key_span: span(),
        key: interner.intern("\\u{e9}"),
        value: JsonValue::String(interner.intern("\\u{e9}")),
    }]);
    let member = JsonMember {
        key_span: span(),
        key: interner.intern("k"),
        value: JsonValue::Array(vec![
            JsonValue::String(interner.intern("q\\\"z")),
            JsonValue::String(interner.intern("b\\\\s")),
            nested,
        ]),
    };
    let literal = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::JsonValue(JsonValue::Object(vec![member]))),
        Some(map_ty),
    );
    let hir = program_with_entry(vec![stmt(
        1,
        HirStatementKind::Local(local(21, interner.intern("m"), map_ty, Some(literal))),
    )]);
    let code = emit(&hir, &types, &interner).expect("map literal emits");
    assert!(code.contains(r#""q\"z""#), "{code}");
    assert!(code.contains(r#""b\\s""#), "{code}");
    assert!(code.contains("\"é\": \"é\""), "{code}");
}

// --- map receiver rows (need a7b6cbd3) ---

// --- copia receiver rows (need a7b6cbd3) ---

#[test]
fn set_inclusion_methods_emit_python_set_comparison_operators() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let set_ty = types.intern(Type::Set(int_ty));

    let method_call = |id_base: u32, name: &str, interner: &mut Interner| {
        stmt(
            id_base,
            HirStatementKind::Expr(expr(
                id_base + 1,
                HirExpressionKind::FormatCall(
                    interner.intern("§"),
                    vec![expr(
                        id_base + 2,
                        HirExpressionKind::MethodCall(
                            Box::new(expr(
                                id_base + 3,
                                HirExpressionKind::Path(DefId(31)),
                                Some(set_ty),
                            )),
                            interner.intern(name),
                            Vec::new(),
                            vec![radix_hir::HirCallArg {
                                name: None,
                                expr: expr(
                                    id_base + 4,
                                    HirExpressionKind::Path(DefId(32)),
                                    Some(set_ty),
                                ),
                                spread: false,
                                marker: None,
                                span: span(),
                            }],
                            None,
                        ),
                        Some(bool_ty),
                    )],
                ),
                None,
            )),
        )
    };

    let hir = program_with_entry(vec![
        stmt(
            1,
            HirStatementKind::Local(local(
                31,
                interner.intern("left"),
                set_ty,
                Some(expr(2, HirExpressionKind::Empty, Some(set_ty))),
            )),
        ),
        stmt(
            3,
            HirStatementKind::Local(local(
                32,
                interner.intern("right"),
                set_ty,
                Some(expr(4, HirExpressionKind::Empty, Some(set_ty))),
            )),
        ),
        method_call(10, "subset", &mut interner),
        method_call(20, "subseteq", &mut interner),
        method_call(30, "supset", &mut interner),
        method_call(40, "supseteq", &mut interner),
    ]);
    let code = emit(&hir, &types, &interner).expect("set inclusion methods emit");
    assert!(code.contains("(l_left < l_right)"), "{code}");
    assert!(code.contains("(l_left <= l_right)"), "{code}");
    assert!(code.contains("(l_left > l_right)"), "{code}");
    assert!(code.contains("(l_left >= l_right)"), "{code}");
}

#[test]
fn range_inclusion_methods_emit_interval_helpers() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(int_ty);
    let bool_ty = types.primitive(Primitive::Bool);

    let make_range = |base: u32, s: u64, e: u64, kind: radix_hir::HirRangeKind| {
        expr(
            base,
            HirExpressionKind::Range {
                start: Box::new(expr(
                    base + 1,
                    HirExpressionKind::Literal(HirLiteral::Int(s)),
                    Some(int_ty),
                )),
                end: Box::new(expr(
                    base + 2,
                    HirExpressionKind::Literal(HirLiteral::Int(e)),
                    Some(int_ty),
                )),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind,
                implied_start: false,
                descending: false,
            },
            Some(range_ty),
        )
    };
    let method_call = |id: u32, name: &str, interner: &mut Interner| {
        stmt(
            id,
            HirStatementKind::Expr(expr(
                id + 1,
                HirExpressionKind::MethodCall(
                    Box::new(expr(
                        id + 2,
                        HirExpressionKind::Path(DefId(41)),
                        Some(range_ty),
                    )),
                    interner.intern(name),
                    Vec::new(),
                    vec![radix_hir::HirCallArg {
                        expr: expr(id + 3, HirExpressionKind::Path(DefId(42)), Some(range_ty)),
                        name: None,
                        marker: None,
                        spread: false,
                        span: Span::default(),
                    }],
                    None,
                ),
                Some(bool_ty),
            )),
        )
    };

    let hir = program_with_entry(vec![
        stmt(
            1,
            HirStatementKind::Local(local(
                41,
                interner.intern("left"),
                range_ty,
                Some(make_range(2, 1, 5, radix_hir::HirRangeKind::Exclusive)),
            )),
        ),
        stmt(
            6,
            HirStatementKind::Local(local(
                42,
                interner.intern("right"),
                range_ty,
                Some(make_range(7, 1, 4, radix_hir::HirRangeKind::Inclusive)),
            )),
        ),
        method_call(10, "subset", &mut interner),
        method_call(20, "subseteq", &mut interner),
        method_call(30, "supset", &mut interner),
        method_call(40, "supseteq", &mut interner),
    ]);
    let code = emit(&hir, &types, &interner).expect("range inclusion methods emit");
    assert!(
        code.contains("def _faber_interval_closed_bounds("),
        "{code}"
    );
    assert!(
        code.contains("_faber_interval_subset(l_left, l_right)"),
        "{code}"
    );
    assert!(
        code.contains("_faber_interval_subseteq(l_left, l_right)"),
        "{code}"
    );
    assert!(
        code.contains("_faber_interval_supset(l_left, l_right)"),
        "{code}"
    );
    assert!(
        code.contains("_faber_interval_supseteq(l_left, l_right)"),
        "{code}"
    );
}

#[test]
fn range_inclusion_implied_start_preserves_ascending_only_empty_bounds() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(int_ty);
    let bool_ty = types.primitive(Primitive::Bool);

    let neg_one = |base: u32| {
        expr(
            base,
            HirExpressionKind::Unary(
                radix_hir::HirUnOp::Neg,
                Box::new(expr(
                    base + 1,
                    HirExpressionKind::Literal(HirLiteral::Int(1)),
                    Some(int_ty),
                )),
            ),
            Some(int_ty),
        )
    };
    let implied_neg_range = |base: u32, kind: radix_hir::HirRangeKind| {
        expr(
            base,
            HirExpressionKind::Range {
                start: Box::new(expr(
                    base + 1,
                    HirExpressionKind::Literal(HirLiteral::Int(0)),
                    Some(int_ty),
                )),
                end: Box::new(neg_one(base + 2)),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind,
                implied_start: true,
                descending: false,
            },
            Some(range_ty),
        )
    };
    let explicit_range = |base: u32, s: u64, e: u64, kind: radix_hir::HirRangeKind| {
        expr(
            base,
            HirExpressionKind::Range {
                start: Box::new(expr(
                    base + 1,
                    HirExpressionKind::Literal(HirLiteral::Int(s)),
                    Some(int_ty),
                )),
                end: Box::new(expr(
                    base + 2,
                    HirExpressionKind::Literal(HirLiteral::Int(e)),
                    Some(int_ty),
                )),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind,
                implied_start: false,
                descending: false,
            },
            Some(range_ty),
        )
    };
    let method_call = |id: u32, recv: DefId, arg: DefId, name: &str, interner: &mut Interner| {
        stmt(
            id,
            HirStatementKind::Expr(expr(
                id + 1,
                HirExpressionKind::MethodCall(
                    Box::new(expr(id + 2, HirExpressionKind::Path(recv), Some(range_ty))),
                    interner.intern(name),
                    Vec::new(),
                    vec![radix_hir::HirCallArg {
                        expr: expr(id + 3, HirExpressionKind::Path(arg), Some(range_ty)),
                        name: None,
                        marker: None,
                        spread: false,
                        span: Span::default(),
                    }],
                    None,
                ),
                Some(bool_ty),
            )),
        )
    };

    let hir = program_with_entry(vec![
        stmt(
            1,
            HirStatementKind::Local(local(
                51,
                interner.intern("empty_excl"),
                range_ty,
                Some(implied_neg_range(2, radix_hir::HirRangeKind::Exclusive)),
            )),
        ),
        stmt(
            10,
            HirStatementKind::Local(local(
                52,
                interner.intern("empty_incl"),
                range_ty,
                Some(implied_neg_range(11, radix_hir::HirRangeKind::Inclusive)),
            )),
        ),
        stmt(
            20,
            HirStatementKind::Local(local(
                53,
                interner.intern("unit"),
                range_ty,
                Some(explicit_range(21, 0, 1, radix_hir::HirRangeKind::Exclusive)),
            )),
        ),
        method_call(30, DefId(51), DefId(53), "subseteq", &mut interner),
        method_call(40, DefId(51), DefId(53), "subset", &mut interner),
        method_call(50, DefId(53), DefId(52), "subseteq", &mut interner),
    ]);
    let code = emit(&hir, &types, &interner).expect("implied-start range inclusion emits");
    assert!(
        code.contains("l_empty_excl = (0, (-1), False, 1, True)"),
        "{code}"
    );
    assert!(
        code.contains("l_empty_incl = (0, (-1), True, 1, True)"),
        "{code}"
    );
    assert!(code.contains("asc_only = len(v) > 4 and v[4]"), "{code}");
    assert!(
        code.contains("if s > e or (not inc and s == e):\n            return None"),
        "{code}"
    );
}

// --- collection conversion rows (need a7b6cbd3) ---

// --- tabula iteration rows (need a7b6cbd3, unit 4) ---
