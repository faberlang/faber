use super::*;
use crate::SwiftCodegen;
use radix_hir::{DefId, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

/// A codegen whose function 0 is named `x`, so `Path(DefId(0))` prints `x`.
fn codegen_with_x(types: &'static TypeTable) -> SwiftCodegen<'static> {
    let mut interner = Interner::new();
    let name = interner.intern("x");
    let func = HirFunction {
        name,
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
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(0),
            kind: HirItemKind::Function(Box::new(func)),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        types,
        Box::leak(Box::new(interner)),
    )
}

fn x_of(ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(0)),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

struct Ids {
    number: TypeId,
    text: TypeId,
}

fn table() -> (&'static TypeTable, Ids) {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let ids = Ids { number, text };
    (Box::leak(Box::new(types)), ids)
}

fn emit_with(
    codegen: &SwiftCodegen<'_>,
    positive: bool,
    expr: &HirExpression,
    ty: TypeId,
) -> Result<String, CodegenError> {
    let mut writer = CodeWriter::new();
    generate_type_check_expr(codegen, positive, expr, ty, &mut writer)?;
    Ok(writer.finish())
}

#[test]
fn differing_type_check_fails_closed() {
    let (types, ids) = table();
    let codegen = codegen_with_x(types);
    let err = emit_with(&codegen, true, &x_of(ids.number), ids.text).unwrap_err();
    let issue = err
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone());
    assert_eq!(
        issue.as_deref(),
        Some("swift_expr_not_implemented_not_yet"),
        "{err:?}"
    );
}

#[test]
fn union_member_type_check_uses_its_associated_value_case() {
    let mut table = radix_types::TypeTable::new();
    let number = table.primitive(Primitive::Int);
    let text = table.primitive(Primitive::String);
    let union = table.intern(radix_types::Type::Union(vec![number, text]));
    let types = Box::leak(Box::new(table));
    let codegen = codegen_with_x(types);

    let output = emit_with(&codegen, true, &x_of(union), text)
        .expect("a union member type test lowers to a case check");
    assert!(output.contains("if case .textus = x"), "{output}");
}

#[test]
fn valor_union_and_nullable_type_checks_expand_helpers_with_single_eval() {
    let mut table = radix_types::TypeTable::new();
    let value = table.primitive(Primitive::Value);
    let number = table.primitive(Primitive::Int);
    let text = table.primitive(Primitive::String);
    let int_or_text = table.intern(radix_types::Type::Union(vec![number, text]));
    let scalar_alias = table.intern(radix_types::Type::Alias(DefId(91), int_or_text));
    let nullable_int = table.option(number);
    let types = Box::leak(Box::new(table));
    let codegen = codegen_with_x(types);

    let pos = emit_with(&codegen, true, &x_of(value), int_or_text)
        .expect("valor union target expands into constituent helpers");
    assert!(
        pos.contains("let _v = x; return ")
            && pos.contains("faberValorIsN(_v)")
            && pos.contains("faberValorIsS(_v)")
            && pos.contains(" || ")
            && !pos.contains("return !("),
        "{pos}"
    );

    let neg = emit_with(&codegen, false, &x_of(value), int_or_text)
        .expect("negated valor union target preserves polarity");
    assert!(
        neg.contains("let _v = x; return !(")
            && neg.contains("faberValorIsN(_v)")
            && neg.contains("faberValorIsS(_v)")
            && neg.contains(" || "),
        "{neg}"
    );

    let nullable = emit_with(&codegen, true, &x_of(value), nullable_int)
        .expect("nullable valor target includes nil check helper");
    assert!(
        nullable.contains("faberValorIsN(_v)") && nullable.contains("faberValorIsNihil(_v)"),
        "{nullable}"
    );

    let alias_valor = emit_with(&codegen, true, &x_of(value), scalar_alias)
        .expect("valor type check must peel union type aliases");
    assert!(
        alias_valor.contains("faberValorIsN(_v)") && alias_valor.contains("faberValorIsS(_v)"),
        "{alias_valor}"
    );
}

#[test]
fn union_subject_handles_union_aliases_nullable_and_disjoint_targets() {
    let mut table = radix_types::TypeTable::new();
    let number = table.primitive(Primitive::Int);
    let text = table.primitive(Primitive::String);
    let boolean = table.primitive(Primitive::Bool);
    let float = table.primitive(Primitive::Float);

    let subject_union = table.intern(radix_types::Type::Union(vec![number, text, boolean]));
    let scalar_union = table.intern(radix_types::Type::Union(vec![number, text]));
    let scalar_alias = table.intern(radix_types::Type::Alias(DefId(92), scalar_union));
    let nullable_number = table.option(number);
    let disjoint_union = table.intern(radix_types::Type::Union(vec![float]));
    let opt_subject = table.option(subject_union);
    let types = Box::leak(Box::new(table));
    let codegen = codegen_with_x(types);

    let neg_alias = emit_with(&codegen, false, &x_of(subject_union), scalar_alias)
        .expect("union subject against negated union alias emits switch");
    assert!(
        neg_alias.contains("switch x { case ")
            && neg_alias.contains(".numerus")
            && neg_alias.contains(".textus")
            && neg_alias.contains(": return false; default: return true"),
        "{neg_alias}"
    );

    let nullable_target = emit_with(&codegen, true, &x_of(subject_union), nullable_number)
        .expect("union subject against nullable target matches overlapping member");
    assert!(
        nullable_target.contains("if case .numerus = x { return true }; return false"),
        "{nullable_target}"
    );

    let disjoint_pos = emit_with(&codegen, true, &x_of(subject_union), disjoint_union)
        .expect("disjoint union target evaluates once and returns false");
    assert!(
        disjoint_pos.contains("let _ = x; return false"),
        "{disjoint_pos}"
    );

    let disjoint_neg = emit_with(&codegen, false, &x_of(subject_union), disjoint_union)
        .expect("negated disjoint union target evaluates once and returns true");
    assert!(
        disjoint_neg.contains("let _ = x; return true"),
        "{disjoint_neg}"
    );

    let opt_union_nullable = emit_with(&codegen, true, &x_of(opt_subject), nullable_number)
        .expect("optional union subject against nullable target accepts nil and matching member");
    assert!(
        opt_union_nullable.contains("guard let _v = x else { return true }")
            && opt_union_nullable.contains("case .numerus: return true"),
        "{opt_union_nullable}"
    );
}

#[test]
fn universal_value_target_evaluates_true_for_optional_and_union_subjects() {
    let mut table = radix_types::TypeTable::new();
    let number = table.primitive(Primitive::Int);
    let text = table.primitive(Primitive::String);
    let value = table.primitive(Primitive::Value);
    let opt_int = table.option(number);
    let union_subject = table.intern(radix_types::Type::Union(vec![number, text]));
    let value_or_text = table.intern(radix_types::Type::Union(vec![value, text]));
    let types = Box::leak(Box::new(table));
    let codegen = codegen_with_x(types);

    for (subject, target, positive, expected) in [
        (opt_int, value, true, "let _ = x; return true"),
        (opt_int, value, false, "let _ = x; return false"),
        (opt_int, value_or_text, true, "let _ = x; return true"),
        (union_subject, value, true, "let _ = x; return true"),
        (union_subject, value, false, "let _ = x; return false"),
        (union_subject, value_or_text, true, "let _ = x; return true"),
    ] {
        let out = emit_with(&codegen, positive, &x_of(subject), target)
            .expect("universal value target must emit single-eval boolean");
        assert!(out.contains(expected), "{out}");
    }
}

#[test]
fn unsupported_valor_tag_check_reports_not_yet() {
    let mut table = radix_types::TypeTable::new();
    let value = table.primitive(Primitive::Value);
    let genus = table.intern(radix_types::Type::Struct(DefId(77)));
    let mut deep = table.primitive(Primitive::Int);
    for idx in 0..17u32 {
        deep = table.intern(radix_types::Type::Alias(DefId(100 + idx), deep));
    }
    let types = Box::leak(Box::new(table));
    let codegen = codegen_with_x(types);

    for (label, positive, target) in [
        ("genus positive", true, genus),
        ("genus negative", false, genus),
        ("depth limit", true, deep),
    ] {
        let err = emit_with(&codegen, positive, &x_of(value), target).unwrap_err();
        let issue = err
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.as_str());
        assert_eq!(
            issue,
            Some("swift_tag_check_unsupported_not_yet"),
            "{label}: {err:?}"
        );
    }
}
