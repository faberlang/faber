use super::*;
use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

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

fn int_expr(v: u64) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(v)),
        ty: None,
        span: Span::new(0, 0),
    }
}

#[test]
fn sparse_membership_dispatch() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let sparse = types.sparsa_with_shape(element, shape);
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(sparse),
        span: Span::new(0, 0),
    };
    let indices = one_arg(int_expr(1));
    for name in ["habet", "contains"] {
        assert_eq!(
            method_call(&receiver, name, &indices, &types),
            "([:][1] != nil)"
        );
    }
    let two_indices = [indices[0].clone(), indices[0].clone()];
    for (name, args) in [
        ("continet", indices.as_slice()),
        ("habet", two_indices.as_slice()),
        ("contains", two_indices.as_slice()),
        ("habet", &[][..]),
        ("contains", &[][..]),
    ] {
        let mut interner = Interner::new();
        let method = interner.intern(name);
        let codegen = codegen_with_interner(&types, &mut interner);
        let error =
            generate_method_call_expr(&codegen, &receiver, method, args, &mut CodeWriter::new())
                .unwrap_err();
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "kind" && arg.value == "Sparsa")
        );
    }
}

#[test]
fn sparse_compatibility_aliases_keep_receiver_and_arity() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let sparse = types.sparsa_with_shape(element, shape);
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(sparse),
        span: Span::new(0, 0),
    };
    let one = one_arg(int_expr(1));
    let two = [one[0].clone(), one[0].clone()];
    for (canonical, alias, args) in [
        ("accipe", "get", one.as_slice()),
        ("ponde", "set", two.as_slice()),
        ("longitudo", "length", &[][..]),
        ("densata", "densify", &[][..]),
    ] {
        assert_eq!(
            method_call(&receiver, canonical, args, &types),
            method_call(&receiver, alias, args, &types)
        );
    }
    for alias in ["get", "set"] {
        let mut interner = Interner::new();
        let method = interner.intern(alias);
        let codegen = codegen_with_interner(&types, &mut interner);
        let error =
            generate_method_call_expr(&codegen, &receiver, method, &[], &mut CodeWriter::new())
                .unwrap_err();
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "kind" && arg.value == "Sparsa")
        );
    }
}

#[test]
fn map_and_set_habet_keep_receiver_specific_lowering_and_fallback() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let map = types.map(int, int);
    let set = types.intern(Type::Set(int));
    let receiver = |ty| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let args = one_arg(int_expr(1));
    let map_output = method_call(&receiver(map), "habet", &args, &types);
    assert!(map_output.contains("[1] != nil"), "{map_output}");
    let set_output = method_call(&receiver(set), "habet", &args, &types);
    assert!(set_output.contains(".contains(1)"), "{set_output}");
    let fallback = method_call(&receiver(map), "ordinary", &args, &types);
    assert!(fallback.contains(".ordinary(1)"), "{fallback}");
}

#[test]
fn tensor_methods_use_checked_access_and_reject_unlowered_names() {
    let mut types = radix_types::TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(tensor_ty),
        span: Span::new(0, 0),
    };
    let mut interner = Interner::new();
    let accipe = interner.intern("accipe");
    let coordinate = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(int_expr(1))]),
        ty: Some(types.intern(Type::Array(int_ty))),
        span: Span::new(0, 0),
    };
    let codegen = codegen_with_interner(&types, &mut interner);
    let mut writer = CodeWriter::new();
    generate_method_call_expr(
        &codegen,
        &receiver,
        accipe,
        &one_arg(coordinate),
        &mut writer,
    )
    .unwrap();
    assert!(writer.finish().contains(".readElement("));

    let mut interner = Interner::new();
    let unknown = interner.intern("transpose");
    let codegen = codegen_with_interner(&types, &mut interner);
    let mut writer = CodeWriter::new();
    let error = generate_method_call_expr(&codegen, &receiver, unknown, &[], &mut writer)
        .expect_err("unlowered tensor methods must refuse by kind");
    assert!(
        error
            .args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == "swift_type_unsupported_not_yet" })
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| { arg.name == "kind" && arg.value == "Tensor" })
    );
}

#[test]
fn tensor_reple_and_fill_value_forms_emit_fresh_copy_helper() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(tensor_ty),
        span: Span::new(0, 0),
    };
    let value = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Float(0.0)),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };

    for method in ["reple", "fill"] {
        let output = method_call(&receiver, method, &one_arg(value.clone()), &types);
        assert!(output.contains(".filled("), "{method} emitted: {output}");
        assert!(!output.contains(".reple("), "{method} emitted: {output}");
    }
}

fn map_index_out(value_optional: bool, result_optional: Option<bool>) -> String {
    let mut types = radix_types::TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let value_ty = if value_optional {
        types.intern(Type::Option(int_ty))
    } else {
        int_ty
    };
    let map_ty = types.intern(Type::Map(int_ty, value_ty));
    let result_ty = result_optional.map(|optional| {
        if optional {
            types.intern(Type::Option(int_ty))
        } else {
            int_ty
        }
    });
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(map_ty),
        span: Span::new(0, 0),
    };
    let codegen = test_codegen(&types);
    let mut writer = CodeWriter::new();
    generate_index_expr(&codegen, &receiver, &int_expr(1), result_ty, &mut writer).unwrap();
    writer.finish()
}

/// SW-7: with no recorded result type the map's own value type decides.
#[test]
fn map_read_without_result_type_unwraps_from_value_type() {
    assert!(map_index_out(false, None).contains("guard let _fabmapval"));
}

// ── Codex-gap S7-U2: collections surface promo helpers ──────────────

/// Codegen context over a caller-provided interner (symbols must be
/// interned before the codegen is built so `resolve_symbol` sees them).
fn codegen_with_interner<'a>(types: &'a TypeTable, interner: &'a mut Interner) -> SwiftCodegen<'a> {
    let combine = interner.intern("combine");
    let hir: &'static HirModule = Box::leak(Box::new(HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(9),
            def_id: radix_hir::DefId(9),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: combine,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: None,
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
            })),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    SwiftCodegen::new(hir, types, interner)
}

/// An `[Int]` array literal receiver typed as a list.
fn array_receiver(types: &mut TypeTable) -> HirExpression {
    let int_ty = types.primitive(Primitive::Int);
    let array_ty = types.intern(Type::Array(int_ty));
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(int_expr(1)),
            HirArrayElement::Expr(int_expr(2)),
            HirArrayElement::Expr(int_expr(3)),
        ]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    }
}

/// A single-argument call-arg list.
fn one_arg(expr: HirExpression) -> Vec<HirCallArg> {
    vec![HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span: Span::new(0, 0),
    }]
}

fn method_call(
    receiver: &HirExpression,
    method: &str,
    args: &[HirCallArg],
    table: &TypeTable,
) -> String {
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let sym = interner.intern(method);
    let codegen = codegen_with_interner(table, interner);
    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, receiver, sym, args, &mut writer).unwrap();
    writer.finish()
}

// ── Verte ascription ─────────────────────────────────────────────────

#[test]
fn verte_array_ascription_emits_source() {
    let mut types = radix_types::TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let array_ty = types.intern(Type::Array(int_ty));
    let codegen = test_codegen(&types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(int_expr(1)),
            HirArrayElement::Expr(int_expr(2)),
        ]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    // `[1, 2] ∷ list<int>` — no extracted object fields, so the source
    // array literal must be emitted unchanged (previously dropped to `[]`).
    generate_verte_expr(&codegen, &source, array_ty, None, &mut writer).unwrap();
    assert_eq!(writer.finish(), "[1, 2]");
}

#[test]
fn verte_applied_struct_constructor_emits_applied_initializer() {
    // `Cista<int> { item = 7 }`: the cast target is the applied struct and
    // the entries carry the fields; construct it like the bare struct,
    // spelling the applied type (need 78901c3e).
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let mut types = radix_types::TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let cista = types.intern(Type::Struct(radix_hir::DefId(9)));
    let applied = types.intern(Type::Applied(
        cista,
        vec![radix_types::AppliedArg::Type(int_ty)],
    ));
    let item = interner.intern("item");
    let codegen = codegen_with_interner(&types, interner);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(applied),
        span: Span::new(0, 0),
    };
    let entries = vec![radix_hir::HirObjectField {
        key: radix_hir::HirObjectKey::Ident(item),
        value: Some(int_expr(7)),
    }];
    let mut writer = CodeWriter::new();
    generate_verte_expr(&codegen, &source, applied, Some(&entries), &mut writer).unwrap();
    let code = writer.finish();
    assert!(
        code.ends_with("<Int>(item: 7)"),
        "applied struct construction must spell the applied type: {code}"
    );
}

/// CTO-2: Verte with `entries=None` is a plain type-ascription — every
/// type category reachable through that path must preserve the source
/// expression (its emitted text must appear in the output). Regression
/// guard for the S7-U2 source-dropping bug (`[1,2,3] ∷ list<int>` once
/// emitted `[]`).
#[test]
fn verte_ascription_preserves_source_for_all_type_categories() {
    let mut types = radix_types::TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let textus_ty = types.primitive(Primitive::String);

    // Distinctive source whose emission text is deterministic and
    // catalog-free: an array literal.
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(int_expr(7)),
            HirArrayElement::Expr(int_expr(8)),
            HirArrayElement::Expr(int_expr(9)),
        ]),
        ty: None,
        span: Span::new(0, 0),
    };
    let source_text = "[7, 8, 9]";

    // Every Verte target category that reaches the entries=None path.
    let cases: Vec<(radix_types::TypeId, &str)> = vec![
        (types.intern(Type::Array(int_ty)), "array"),
        (types.intern(Type::Map(int_ty, textus_ty)), "map"),
        (types.intern(Type::Set(int_ty)), "set"),
        (types.intern(Type::Struct(radix_hir::DefId(9))), "struct"),
        (
            types.intern(Type::Enum(radix_hir::DefId(9))),
            "enum (catch-all)",
        ),
    ];
    let codegen = test_codegen(&types);

    for (target, label) in cases {
        let mut writer = CodeWriter::new();
        generate_verte_expr(&codegen, &source, target, None, &mut writer).unwrap();
        let out = writer.finish();
        assert!(
            out.contains(source_text),
            "{label} target: Verte ascription must preserve the source expression; \
                 emitted `{out}` does not contain `{source_text}`"
        );
    }
}

// ── Verte ascription onto a tensor carrier ──────────────────────────

/// A plain ascription onto a tensor destination whose source does not spell
/// the same Swift tensor carrier declines by name (`issue` =
/// `swift_type_unsupported_not_yet`, `kind` = `Tensor`): Swift has no
/// unchecked-cast spelling for an unresolved source, and the emitted text
/// could only fail swiftc.
#[test]
fn verte_tensor_ascription_with_foreign_source_declines_by_name() {
    let mut types = radix_types::TypeTable::new();
    let fractus_ty = types.primitive(Primitive::Float);
    let d4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let d8 = types.intern_index(radix_types::IndexExpr::Literal(8));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![d4, d8]));
    let tensor_ty = types.intern(Type::Tensor(fractus_ty, shape));
    let int_ty = types.primitive(Primitive::Int);
    let array_ty = types.intern(Type::Array(int_ty));
    let codegen = test_codegen(&types);
    // A lista source (a different carrier family) and an untyped source both
    // fail to spell the tensor carrier.
    let sources = vec![
        HirExpression {
            id: HirId(0),
            kind: HirExpressionKind::Array(vec![]),
            ty: Some(array_ty),
            span: Span::new(0, 0),
        },
        HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Array(vec![]),
            ty: None,
            span: Span::new(0, 0),
        },
    ];
    for source in &sources {
        let mut writer = CodeWriter::new();
        let error = generate_verte_expr(&codegen, source, tensor_ty, None, &mut writer)
            .expect_err("a foreign source under a tensor ascription must decline");
        let issue = error
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.clone())
            .expect("refusal carries an issue");
        assert_eq!(issue, "swift_type_unsupported_not_yet");
        let kind = error
            .args
            .iter()
            .find(|arg| arg.name == "kind")
            .map(|arg| arg.value.clone())
            .expect("refusal carries a kind");
        assert_eq!(kind, "Tensor");
    }
}

/// An ascription whose source already spells the target tensor carrier is
/// still a no-op: the source is emitted unchanged.
#[test]
fn verte_tensor_ascription_with_matching_carrier_emits_source() {
    let mut types = radix_types::TypeTable::new();
    let fractus_ty = types.primitive(Primitive::Float);
    let d4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let d8 = types.intern_index(radix_types::IndexExpr::Literal(8));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![d4, d8]));
    let tensor_ty = types.intern(Type::Tensor(fractus_ty, shape));
    let codegen = test_codegen(&types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(int_expr(7)),
            HirArrayElement::Expr(int_expr(8)),
        ]),
        ty: Some(tensor_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_verte_expr(&codegen, &source, tensor_ty, None, &mut writer).unwrap();
    assert_eq!(writer.finish(), "[7, 8]");
}

// ── lista access / query ─────────────────────────────────────────────

// ── lista copy / slice / reorder ─────────────────────────────────────

// ── lista mutation ───────────────────────────────────────────────────

// ── tabula access / mutation ─────────────────────────────────────────

/// A receiver whose type is an alias of a tabula is still a tabula; the
/// membership test must not fall through to `Dictionary.contains(_:)`, whose
/// element is the `(key, value)` tuple.
#[test]
fn map_continet_map_membership_peels_alias_receiver() {
    let mut types = radix_types::TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let map_ty = types.intern(Type::Map(int_ty, int_ty));
    let alias_ty = types.intern(Type::Alias(radix_hir::DefId(1), map_ty));
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(radix_hir::DefId(9)),
        ty: Some(alias_ty),
        span: Span::new(0, 0),
    };
    let args = one_arg(int_expr(1));
    assert_eq!(
        method_call(&receiver, "continet", &args, &types),
        "(combine[1] != nil)"
    );
}

/// A `ref` access view of a tabula is still a tabula; peel the access marker
/// before choosing key membership over `contains(_:)`.
#[test]
fn map_continet_map_membership_peels_ref_receiver() {
    let mut types = radix_types::TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let map_ty = types.intern(Type::Map(int_ty, int_ty));
    let ref_ty = types.reference(radix_types::SemanticMutability::Immutable, map_ty);
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(radix_hir::DefId(9)),
        ty: Some(ref_ty),
        span: Span::new(0, 0),
    };
    let args = one_arg(int_expr(1));
    assert_eq!(
        method_call(&receiver, "continet", &args, &types),
        "(combine[1] != nil)"
    );
}

// ── closures / higher-order ──────────────────────────────────────────

#[test]
fn closure_returns_use_the_closures_union_type_not_outer_callable_type() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let textus = types.primitive(Primitive::String);
    let outer_return = types.intern(Type::Union(vec![boolean, numerus]));
    let closure_return = types.intern(Type::Union(vec![textus, numerus]));
    let codegen = test_codegen(&types);
    let outer_carrier = crate::types::type_to_swift(&codegen, outer_return).unwrap();
    let closure_carrier = crate::types::type_to_swift(&codegen, closure_return).unwrap();
    codegen.replace_current_return_type(Some(outer_return));

    let span = Span::new(0, 0);
    let return_block = || {
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                    ty: Some(numerus),
                    span,
                })),
                span,
            }],
            None,
            span,
        )
    };
    let body = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::If {
            cond: Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ty: Some(boolean),
                span,
            }),
            then_block: return_block(),
            then_catch: None,
            else_block: Some(return_block()),
        },
        ty: Some(closure_return),
        span,
    };
    let closure = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Closure(vec![], Some(closure_return), None, Box::new(body)),
        ty: None,
        span,
    };
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &closure, &mut writer).unwrap();
    let output = writer.finish();

    assert!(
        output.contains(&format!("{closure_carrier}.numerus(1)")),
        "closure returns use their own union carrier: {output}"
    );
    assert!(
        !output.contains(&format!("{outer_carrier}.numerus(1)")),
        "the enclosing callable's union carrier must not leak into the closure: {output}"
    );
    assert_eq!(codegen.current_return_type(), Some(outer_return));
}

#[test]
fn list_reperta_is_refused_by_name() {
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let reperta_sym = interner.intern("reperta");
    let mut types = radix_types::TypeTable::new();
    let receiver = array_receiver(&mut types);
    let codegen = codegen_with_interner(&types, interner);
    let args = one_arg(int_expr(1));
    let mut writer = CodeWriter::new();
    let error = generate_method_call_expr(&codegen, &receiver, reperta_sym, &args, &mut writer)
        .expect_err("the list predicate search must fail closed on Swift");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "swift_list_find_unsupported_not_yet"),
        "refusal must name its issue: {error:?}"
    );
}

// ── list: keyed sort (D1.7) ─────────────────────────────────────────

#[test]
fn ordina_with_key_peels_mut_ref_and_alias_receivers() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.intern(Type::Array(int_ty));
    let mut_ref_ty = types.reference(radix_types::SemanticMutability::Mutable, list_ty);
    let alias_ty = types.intern(Type::Alias(radix_hir::DefId(10), mut_ref_ty));
    let key_fn_ty = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![radix_types::ParamType {
            ty: int_ty,
            mode: radix_types::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let key_expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(radix_hir::DefId(9)),
        ty: Some(key_fn_ty),
        span: Span::new(0, 0),
    };
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(radix_hir::DefId(9)),
        ty: Some(alias_ty),
        span: Span::new(0, 0),
    };
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let ordina_sym = interner.intern("ordina");
    let codegen = codegen_with_interner(&types, interner);
    let mut writer = CodeWriter::new();
    generate_method_call_expr(
        &codegen,
        &receiver,
        ordina_sym,
        &one_arg(key_expr),
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(
        out.contains("= { () -> [Int] in"),
        "ordina must assign the sorted copy back to the receiver: {out}"
    );
    assert!(
        out.contains(".enumerated().sorted"),
        "ordina must use stable enumerated sort: {out}"
    );
}

#[test]
fn ordinata_with_text_key_peels_access_marker_receiver() {
    let mut types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let list_ty = types.intern(Type::Array(text_ty));
    let marked_ty = types.reference(radix_types::SemanticMutability::Own, list_ty);
    let key_fn_ty = types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![radix_types::ParamType {
            ty: text_ty,
            mode: radix_types::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: text_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let key_expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(radix_hir::DefId(9)),
        ty: Some(key_fn_ty),
        span: Span::new(0, 0),
    };
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(radix_hir::DefId(9)),
        ty: Some(marked_ty),
        span: Span::new(0, 0),
    };
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let ordinata_sym = interner.intern("ordinata");
    let codegen = codegen_with_interner(&types, interner);
    let mut writer = CodeWriter::new();
    generate_method_call_expr(
        &codegen,
        &receiver,
        ordinata_sym,
        &one_arg(key_expr),
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    assert!(
        out.contains("unicodeScalars.lexicographicallyPrecedes"),
        "text key sort must compare unicodeScalars: {out}"
    );
}

// ── Ref- / alias-wrapped collection receivers through the public dispatch ──

// ── Access-marked receivers through index emission ──

/// Emit `receiver[index]` as a read through `generate_index_expr`.
fn index_read_out(
    receiver: &HirExpression,
    index: &HirExpression,
    types: &TypeTable,
    interner: &'static mut Interner,
) -> String {
    let codegen = codegen_with_interner(types, interner);
    let mut writer = CodeWriter::new();
    generate_index_expr(&codegen, receiver, index, None, &mut writer).unwrap();
    writer.finish()
}

/// A `text` index on an `own`-marked parameter takes the same scalar-index
/// emission as the unmarked receiver, not Swift's plain `String` subscript.
#[test]
fn marked_text_index_uses_scalar_index_emission() {
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let abc = interner.intern("abc");
    let mut types = radix_types::TypeTable::new();
    let textus_ty = types.primitive(Primitive::String);
    let marked_ty = types.reference(radix_types::SemanticMutability::Own, textus_ty);
    let receiver = |ty| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::String(abc)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let unmarked_out = index_read_out(&receiver(textus_ty), &int_expr(0), &types, interner);
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    interner.intern("abc");
    let marked_out = index_read_out(&receiver(marked_ty), &int_expr(0), &types, interner);
    assert!(
        unmarked_out.contains("unicodeScalars"),
        "the unmarked receiver takes the scalar-index emission, got: {unmarked_out}"
    );
    assert_eq!(marked_out, unmarked_out);
}

/// A `tabula` read on a `copy`-marked parameter unwraps Swift's dictionary
/// `Optional` with the trap form, like the unmarked map.
#[test]
fn marked_map_index_unwraps_like_unmarked() {
    let mut types = radix_types::TypeTable::new();
    let textus_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let map_ty = types.intern(Type::Map(textus_ty, int_ty));
    let marked_ty = types.reference(radix_types::SemanticMutability::Copy, map_ty);
    let receiver = |ty| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(radix_hir::DefId(9)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let key = |interner: &mut Interner| HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::String(interner.intern("a"))),
        ty: Some(textus_ty),
        span: Span::new(0, 0),
    };
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let index = key(interner);
    let unmarked_out = index_read_out(&receiver(map_ty), &index, &types, interner);
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let index = key(interner);
    let marked_out = index_read_out(&receiver(marked_ty), &index, &types, interner);
    assert!(
        unmarked_out.contains("guard let _fabmapval"),
        "the unmarked map read unwraps with the trap form, got: {unmarked_out}"
    );
    assert_eq!(marked_out, unmarked_out);
}

fn nested_float_expr(types: &mut TypeTable, depth: usize, value: f64) -> HirExpression {
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let leaf = |value| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };
    let mut expr = leaf(value);
    let mut ty = f32_ty;
    for _ in 0..depth {
        ty = types.intern(Type::Array(ty));
        expr = HirExpression {
            id: HirId(0),
            kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(expr)]),
            ty: Some(ty),
            span: Span::new(0, 0),
        };
    }
    expr
}

/// A rank-two nested float literal flattens exactly once and keeps its shape.
#[test]
fn nested_rank_two_float_literal_flattens_once() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let rows = types.intern_index(IndexExpr::Literal(1));
    let cols = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let target = types.tensor_with_shape(f32_ty, shape);
    let source = nested_float_expr(&mut types, 2, 1.0);
    let interner = Box::leak(Box::new(Interner::new()));
    let codegen = codegen_with_interner(&types, interner);
    assert!(tensor_from_flat_applies(&codegen, &source, target));
    let mut writer = CodeWriter::new();
    generate_tensor_from_flat(&codegen, &source, target, &mut writer).unwrap();
    let swift = writer.finish();
    assert_eq!(swift.matches(".flatMap { $0 }").count(), 1, "got: {swift}");
    assert!(swift.contains("FaberTensor<Float>"), "got: {swift}");
}

/// A literal more deeply nested than the target rank is still refused.
#[test]
fn over_nested_literal_does_not_convert_to_a_lower_rank_tensor() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let rows = types.intern_index(IndexExpr::Literal(1));
    let cols = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let target = types.tensor_with_shape(f32_ty, shape);
    let source = nested_float_expr(&mut types, 3, 1.0);
    let interner = Box::leak(Box::new(Interner::new()));
    let codegen = codegen_with_interner(&types, interner);
    assert!(!tensor_from_flat_applies(&codegen, &source, target));
}

/// A flat runtime source keeps the conversion route that reports a count
/// mismatch, rather than the direct literal initializer.
#[test]
fn flat_rank_two_float_literal_stays_on_the_conversion_route() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let array_ty = types.intern(Type::Array(f32_ty));
    let rows = types.intern_index(IndexExpr::Literal(1));
    let cols = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let target = types.tensor_with_shape(f32_ty, shape);
    let cell = |value| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(cell(1.0)),
            HirArrayElement::Expr(cell(2.0)),
        ]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let interner = Box::leak(Box::new(Interner::new()));
    let codegen = codegen_with_interner(&types, interner);
    assert!(!tensor_from_flat_applies(&codegen, &source, target));
}

/// A runtime `lista` value stays on the checked conversion route even when
/// its element matches the target: the direct initializer would trap on a
/// count mismatch instead of reporting it on the declared error channel.
#[test]
fn runtime_lista_value_stays_on_the_conversion_route() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let array_ty = types.intern(Type::Array(f32_ty));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![four]));
    let target = types.tensor_with_shape(f32_ty, shape);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(radix_hir::DefId(7)),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let interner = Box::leak(Box::new(Interner::new()));
    let codegen = codegen_with_interner(&types, interner);
    assert!(!tensor_from_flat_applies(&codegen, &source, target));
}

/// A static list literal whose element already matches keeps the direct
/// initializer: the authored count is the target's, so the emit stays
/// unchecked.
#[test]
fn static_matching_literal_keeps_the_direct_initializer() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let array_ty = types.intern(Type::Array(f32_ty));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![four]));
    let target = types.tensor_with_shape(f32_ty, shape);
    let cell = |value| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(cell(1.0)),
            HirArrayElement::Expr(cell(2.0)),
            HirArrayElement::Expr(cell(3.0)),
            HirArrayElement::Expr(cell(4.0)),
        ]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let interner = Box::leak(Box::new(Interner::new()));
    let codegen = codegen_with_interner(&types, interner);
    assert!(tensor_from_flat_applies(&codegen, &source, target));
    let mut writer = CodeWriter::new();
    generate_tensor_from_flat(&codegen, &source, target, &mut writer).unwrap();
    let swift = writer.finish();
    assert!(swift.contains("FaberTensor<Float>(data:"), "got: {swift}");
    assert!(!swift.contains(".fromList(data: "), "got: {swift}");
}

/// An array literal with a spread has a runtime-variable count, so it stays on
/// the checked conversion route even when its element matches the target.
#[test]
fn spread_array_literal_stays_on_the_conversion_route() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let array_ty = types.intern(Type::Array(f32_ty));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![four]));
    let target = types.tensor_with_shape(f32_ty, shape);
    let cell = |value| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(cell(1.0)),
            HirArrayElement::Spread(cell(2.0)),
        ]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let interner = Box::leak(Box::new(Interner::new()));
    let codegen = codegen_with_interner(&types, interner);
    assert!(!tensor_from_flat_applies(&codegen, &source, target));
}

/// A `magnitudo N` shape extent may name only a witness the enclosing
/// callable's prologue binds (`let N = <witness>`); without that line the
/// emitted Swift would reference an unbound name, so the literal fails closed.
#[test]
fn tensor_shape_literal_uses_bound_magnitudo_witness_and_fails_closed_without_one() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let name = interner.intern("N");
    let dim = types.intern_index(radix_types::IndexExpr::Param(name));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let codegen = codegen_with_interner(&types, &mut interner);

    let refused = {
        let mut writer = CodeWriter::new();
        write_tensor_shape_literal(&codegen, shape, &mut writer)
    };
    assert!(
        refused.is_err(),
        "unwitnessed magnitudo extent fails closed"
    );

    codegen.replace_current_size_witness_names(vec!["N".to_owned()]);
    let mut writer = CodeWriter::new();
    write_tensor_shape_literal(&codegen, shape, &mut writer)
        .expect("witnessed magnitudo extent emits");
    assert_eq!(writer.finish(), "[N]");
}

/// The holed shape literal spells exactly one inferable extent `nil`; every
/// other extent keeps the plain literal's rules (here the magnitudo witness
/// rule).
#[test]
fn holed_tensor_shape_literal_emits_nil_for_one_hole() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let hole = types.intern_index(radix_types::IndexExpr::Infer(radix_types::IndexVar(0)));
    let witness = interner.intern("N");
    let known = types.intern_index(radix_types::IndexExpr::Param(witness));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![known, hole]));
    let codegen = codegen_with_interner(&types, &mut interner);
    codegen.replace_current_size_witness_names(vec!["N".to_owned()]);

    let mut writer = CodeWriter::new();
    write_tensor_holed_shape_literal(&codegen, shape, &mut writer).expect("one holed extent emits");
    assert_eq!(writer.finish(), "[N, nil]");
}

/// Runtime extents in an optional shape are guarded without comparing nil to zero.
#[test]
fn holed_tensor_shape_literal_guards_runtime_extent() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let runtime = types.intern_index(radix_types::IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarBinding(radix_hir::DefId(9)),
    ));
    let hole = types.intern_index(radix_types::IndexExpr::Infer(radix_types::IndexVar(0)));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![runtime, hole]));
    let plain = types.intern_index(radix_types::IndexExpr::Tuple(vec![runtime]));
    let codegen = codegen_with_interner(&types, &mut interner);
    let mut writer = CodeWriter::new();
    write_tensor_holed_shape_literal(&codegen, shape, &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "({ let _fabshape: [Int?] = [Int(combine), nil]; guard _fabshape.allSatisfy({ $0.map { $0 >= 0 } ?? true }) else { faberFail(\"tensor shape scalar is negative\", 70) }; return _fabshape })()"
    );

    let mut writer = CodeWriter::new();
    write_tensor_shape_literal(&codegen, plain, &mut writer).unwrap();
    assert_eq!(
        writer.finish(),
        "({ let _fabshape = [Int(combine)]; guard _fabshape.allSatisfy({ $0 >= 0 }) else { faberFail(\"tensor shape scalar is negative\", 70) }; return _fabshape })()"
    );
}

/// A tuple with zero or several holes has no unique holed literal; it
/// refuses by name.
#[test]
fn holed_tensor_shape_literal_refuses_any_other_hole_count() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let hole_a = types.intern_index(radix_types::IndexExpr::Infer(radix_types::IndexVar(0)));
    let hole_b = types.intern_index(radix_types::IndexExpr::Infer(radix_types::IndexVar(1)));
    let two = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shapes: Vec<(radix_types::IndexId, &str)> = vec![
        (
            types.intern_index(radix_types::IndexExpr::Tuple(vec![two, two])),
            "zero holes",
        ),
        (
            types.intern_index(radix_types::IndexExpr::Tuple(vec![hole_a, hole_b])),
            "two holes",
        ),
    ];
    let codegen = codegen_with_interner(&types, &mut interner);

    for (shape, label) in shapes {
        let mut writer = CodeWriter::new();
        let error = write_tensor_holed_shape_literal(&codegen, shape, &mut writer)
            .expect_err("a non-single-hole shape must refuse");
        let issue = error
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.clone())
            .expect("refusal carries an issue");
        assert_eq!(issue, "swift_type_unsupported_not_yet", "{label}");
    }
}

/// A generic (`T`) source under a tensor ascription is the cast the checker
/// trusted: Swift spells it as an explicit unchecked cast to the carrier.
#[test]
fn verte_tensor_ascription_with_param_source_casts_to_the_carrier() {
    let mut types = TypeTable::new();
    let fractus_ty = types.primitive(Primitive::Float);
    let d8 = types.intern_index(radix_types::IndexExpr::Literal(8));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![d8]));
    let tensor_ty = types.intern(Type::Tensor(fractus_ty, shape));
    let param_ty = types.intern(Type::Param(radix_lexer::Symbol(0)));
    let codegen = test_codegen(&types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![]),
        ty: Some(param_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    generate_verte_expr(&codegen, &source, tensor_ty, None, &mut writer).unwrap();
    let code = writer.finish();
    assert_eq!(code, "([] as! FaberTensor<Double>)");
}

/// A concrete source of another carrier family still declines by name under
/// a tensor ascription; the `as!` cast is for unresolved generics only.
#[test]
fn verte_tensor_ascription_with_differing_concrete_carrier_declines() {
    let mut types = TypeTable::new();
    let fractus_ty = types.primitive(Primitive::Float);
    let numerus_ty = types.primitive(Primitive::Int);
    let d8 = types.intern_index(radix_types::IndexExpr::Literal(8));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![d8]));
    let tensor_ty = types.intern(Type::Tensor(fractus_ty, shape));
    let int_tensor = types.intern(Type::Tensor(numerus_ty, shape));
    let codegen = test_codegen(&types);
    // A differing concrete carrier (an int tensor under a float-tensor
    // target) has no Swift spelling: decline by name. The `as!` cast is
    // for unresolved generics only.
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![]),
        ty: Some(int_tensor),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    let error = generate_verte_expr(&codegen, &source, tensor_ty, None, &mut writer)
        .expect_err("a differing concrete carrier must decline");
    let kind = error
        .args
        .iter()
        .find(|arg| arg.name == "kind")
        .map(|arg| arg.value.clone())
        .expect("refusal carries a kind");
    assert_eq!(kind, "Tensor");
}

#[test]
fn tensor_index_array_literal_casts_each_coordinate_to_int() {
    let mut types = TypeTable::new();
    let i32_ty = types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::I32,
    ));
    let numerus_ty = types.primitive(Primitive::Int);
    let array_ty = types.intern(Type::Array(numerus_ty));
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = SwiftCodegen::new(&hir, &types, &interner);

    let indices = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(i32_ty),
                span: Span::new(0, 0),
            }),
            HirArrayElement::Expr(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                ty: Some(numerus_ty),
                span: Span::new(0, 0),
            }),
        ]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    write_tensor_indices(&codegen, &indices, &mut writer).unwrap();
    assert_eq!(writer.finish(), "[Int(1), Int(2)]");

    let empty = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Array(vec![]),
        ty: Some(array_ty),
        span: Span::new(0, 0),
    };
    let mut empty_writer = CodeWriter::new();
    write_tensor_indices(&codegen, &empty, &mut empty_writer).unwrap();
    assert_eq!(empty_writer.finish(), "[Int]()");
}

#[test]
fn mutating_method_on_map_index_uses_faber_map_value_lvalue() {
    let mut types = TypeTable::new();
    let key_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.array(int_ty);
    let map_ty = types.map(key_ty, list_ty);

    let mut interner = Interner::new();
    let appende = interner.intern("appende");
    let key_sym = interner.intern("k");
    let codegen = codegen_with_interner(&types, &mut interner);

    let map_expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Empty,
        ty: Some(map_ty),
        span: Span::new(0, 0),
    };
    let key_expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::String(key_sym)),
        ty: Some(key_ty),
        span: Span::new(0, 0),
    };
    let receiver = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Index(Box::new(map_expr), Box::new(key_expr)),
        ty: Some(list_ty),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_expr(2),
        span: Span::new(0, 0),
    };

    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &receiver, appende, &[arg], &mut writer).unwrap();
    let out = writer.finish();
    assert!(
        out.contains(".faberMapValue.append(2)"),
        "expected in-place .faberMapValue.append(2), got: {out}"
    );
    assert!(codegen.uses_trap_helpers.get());
}

#[test]
fn pop_on_map_indexed_list_and_stack_evaluates_key_only_once() {
    let mut types = TypeTable::new();
    let key_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.array(int_ty);
    let stack_ty = types.stack(int_ty);
    let map_list_ty = types.map(key_ty, list_ty);
    let map_stack_ty = types.map(key_ty, stack_ty);

    let mut interner = Interner::new();
    let detrahe = interner.intern("detrahe");
    let next_key = interner.intern("nextKey");
    let codegen = codegen_with_interner(&types, &mut interner);

    let next_key_call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(radix_types::DefId(9)),
                ty: None,
                span: Span::new(0, 0),
            }),
            vec![],
            vec![],
            None,
        ),
        ty: Some(key_ty),
        span: Span::new(0, 0),
    };
    let _ = next_key;

    for (map_ty, val_ty) in [(map_list_ty, list_ty), (map_stack_ty, stack_ty)] {
        let map_expr = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Path(radix_types::DefId(9)),
            ty: Some(map_ty),
            span: Span::new(0, 0),
        };
        let receiver = HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Index(Box::new(map_expr), Box::new(next_key_call.clone())),
            ty: Some(val_ty),
            span: Span::new(0, 0),
        };
        let mut writer = CodeWriter::new();
        generate_method_call_expr(&codegen, &receiver, detrahe, &[], &mut writer).unwrap();
        let out = writer.finish();
        assert_eq!(
            out.matches(".faberMapValue").count(),
            1,
            "expected receiver (and key call) to be evaluated once, got: {out}"
        );
        assert!(
            out.contains("removeLast()"),
            "expected removeLast() in pop helper, got: {out}"
        );
    }
}

#[test]
fn bounded_append_on_map_indexed_array_and_stack_evaluates_key_only_once() {
    let mut types = TypeTable::new();
    let key_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_list_ty = types.intern(Type::BoundedArray {
        element: int_ty,
        capacity: cap,
    });
    let bounded_stack_ty = types.intern(Type::BoundedStack {
        element: int_ty,
        capacity: cap,
    });
    let map_list_ty = types.map(key_ty, bounded_list_ty);
    let map_stack_ty = types.map(key_ty, bounded_stack_ty);

    let mut interner = Interner::new();
    let appende = interner.intern("appende");
    let codegen = codegen_with_interner(&types, &mut interner);

    let next_key_call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(radix_types::DefId(9)),
                ty: None,
                span: Span::new(0, 0),
            }),
            vec![],
            vec![],
            None,
        ),
        ty: Some(key_ty),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_expr(7),
        span: Span::new(0, 0),
    };

    for (map_ty, val_ty) in [
        (map_list_ty, bounded_list_ty),
        (map_stack_ty, bounded_stack_ty),
    ] {
        let map_expr = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Path(radix_types::DefId(9)),
            ty: Some(map_ty),
            span: Span::new(0, 0),
        };
        let receiver = HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Index(Box::new(map_expr), Box::new(next_key_call.clone())),
            ty: Some(val_ty),
            span: Span::new(0, 0),
        };
        let mut writer = CodeWriter::new();
        generate_method_call_expr(
            &codegen,
            &receiver,
            appende,
            std::slice::from_ref(&arg),
            &mut writer,
        )
        .unwrap();
        let out = writer.finish();
        assert_eq!(
            out.matches("let _fabidx0 =").count(),
            1,
            "expected key to be bound once into _fabidx0, got: {out}"
        );
        assert!(
            out.contains("[_fabidx0].faberMapValue.count >= 4")
                && out.contains("let _fabval = 7")
                && out.contains("[_fabidx0].faberMapValue.append(_fabval)"),
            "expected capacity check before _fabval and append on _fabidx0 place, got: {out}"
        );
        assert!(
            !out.contains("inout"),
            "expected no inout closure capture for bounded append, got: {out}"
        );
    }
}

#[test]
fn mutating_method_on_map_indexed_tuple_preserves_faber_map_value() {
    let mut types = TypeTable::new();
    let key_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.array(int_ty);
    let tuple_ty = types.tuple(vec![list_ty, int_ty]);
    let map_ty = types.map(key_ty, tuple_ty);

    let mut interner = Interner::new();
    let appende = interner.intern("appende");
    let key_sym = interner.intern("k");
    let codegen = codegen_with_interner(&types, &mut interner);

    let map_expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Empty,
        ty: Some(map_ty),
        span: Span::new(0, 0),
    };
    let key_expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::String(key_sym)),
        ty: Some(key_ty),
        span: Span::new(0, 0),
    };
    let map_lookup = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Index(Box::new(map_expr), Box::new(key_expr)),
        ty: Some(tuple_ty),
        span: Span::new(0, 0),
    };
    let receiver = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Index(Box::new(map_lookup), Box::new(int_expr(0))),
        ty: Some(list_ty),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_expr(2),
        span: Span::new(0, 0),
    };

    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &receiver, appende, &[arg], &mut writer).unwrap();
    let out = writer.finish();
    assert!(
        out.contains(".faberMapValue.0.append(2)"),
        "expected .faberMapValue.0.append(2) through tuple index, got: {out}"
    );
}

#[test]
fn bounded_append_reading_own_receiver_avoids_inout_exclusivity() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_list_ty = types.intern(Type::BoundedArray {
        element: int_ty,
        capacity: cap,
    });

    let mut interner = Interner::new();
    let appende = interner.intern("appende");
    let longitudo = interner.intern("longitudo");
    let codegen = codegen_with_interner(&types, &mut interner);

    let xs_expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(radix_types::DefId(9)),
        ty: Some(bounded_list_ty),
        span: Span::new(0, 0),
    };
    let len_call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(
            Box::new(xs_expr.clone()),
            longitudo,
            vec![],
            vec![],
            None,
        ),
        ty: Some(int_ty),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: len_call,
        span: Span::new(0, 0),
    };

    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &xs_expr, appende, &[arg], &mut writer).unwrap();
    let out = writer.finish();
    assert!(
        out.contains("let _fabval = combine.count") && out.contains("combine.append(_fabval)"),
        "expected _fabval binding and append without inout exclusivity, got: {out}"
    );
    assert!(!out.contains("inout"));
}

#[test]
fn bounded_append_on_call_field_receiver_binds_root_once() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_list_ty = types.intern(Type::BoundedArray {
        element: int_ty,
        capacity: cap,
    });

    let mut interner = Interner::new();
    let appende = interner.intern("appende");
    let items = interner.intern("items");
    let codegen = codegen_with_interner(&types, &mut interner);

    let next_object_call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(radix_types::DefId(9)),
                ty: None,
                span: Span::new(0, 0),
            }),
            vec![],
            vec![],
            None,
        ),
        ty: None,
        span: Span::new(0, 0),
    };
    let receiver = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Field(Box::new(next_object_call), items),
        ty: Some(bounded_list_ty),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_expr(7),
        span: Span::new(0, 0),
    };

    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &receiver, appende, &[arg], &mut writer).unwrap();
    let out = writer.finish();
    assert_eq!(
        out.matches("combine()").count(),
        1,
        "expected call receiver root to be evaluated once, got: {out}"
    );
    assert!(
        out.contains("let _fabroot0 = combine();")
            && out.contains("_fabroot0.items.count >= 4")
            && out.contains("_fabroot0.items.append(_fabval)"),
        "expected _fabroot0 binding and reuse across checks/append, got: {out}"
    );
}

#[test]
fn bounded_append_nested_index_validates_outer_before_evaluating_inner() {
    let mut types = TypeTable::new();
    let key_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_list_ty = types.intern(Type::BoundedArray {
        element: int_ty,
        capacity: cap,
    });
    let inner_list_ty = types.array(bounded_list_ty);
    let map_ty = types.map(key_ty, inner_list_ty);

    let mut interner = Interner::new();
    let appende = interner.intern("appende");
    let missing = interner.intern("missing");
    let codegen = codegen_with_interner(&types, &mut interner);

    let map_expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(radix_types::DefId(9)),
        ty: Some(map_ty),
        span: Span::new(0, 0),
    };
    let outer_key = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::String(missing)),
        ty: Some(key_ty),
        span: Span::new(0, 0),
    };
    let outer_lookup = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Index(Box::new(map_expr), Box::new(outer_key)),
        ty: Some(inner_list_ty),
        span: Span::new(0, 0),
    };
    let side_effect_idx = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Path(radix_types::DefId(9)),
                ty: None,
                span: Span::new(0, 0),
            }),
            vec![],
            vec![],
            None,
        ),
        ty: Some(int_ty),
        span: Span::new(0, 0),
    };
    let receiver = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Index(Box::new(outer_lookup), Box::new(side_effect_idx)),
        ty: Some(bounded_list_ty),
        span: Span::new(0, 0),
    };
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_expr(7),
        span: Span::new(0, 0),
    };

    let mut writer = CodeWriter::new();
    generate_method_call_expr(&codegen, &receiver, appende, &[arg], &mut writer).unwrap();
    let out = writer.finish();
    let outer_check = out
        .find("_ = combine[_fabidx0].faberMapValue;")
        .expect("expected outer lookup validation");
    let inner_bind = out
        .find("let _fabidx1 = combine();")
        .expect("expected inner index binding");
    assert!(
        outer_check < inner_bind,
        "outer lookup must trap before inner index is evaluated, got: {out}"
    );
    assert_eq!(
        out.matches("combine()").count(),
        1,
        "expected side-effecting inner index to be evaluated once, got: {out}"
    );
}

#[test]
fn unresolved_array_shape_is_rejected_in_each_literal_route() {
    let types = TypeTable::new();
    let destination = types.primitive(Primitive::Int);
    let codegen = test_codegen(&types);
    let hole = || HirArrayElement::Infer(Span::default());
    let cases = [
        vec![hole()],
        vec![HirArrayElement::Spread(int_expr(1)), hole()],
    ];
    for elements in &cases {
        let error =
            generate_array_expr(&codegen, elements, None, &mut CodeWriter::new()).unwrap_err();
        assert_eq!(
            error.args,
            vec![DiagnosticArg::new(
                "issue",
                "swift_shape_inference_hole_unresolved"
            )]
        );
    }
    let error = write_valor_array_literal(&codegen, &cases[1], destination, &mut CodeWriter::new())
        .unwrap_err();
    assert_eq!(
        error.args,
        vec![DiagnosticArg::new(
            "issue",
            "swift_shape_inference_hole_unresolved"
        )]
    );
}
