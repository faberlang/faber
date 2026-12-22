use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirLiteral, HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, Type};

fn span() -> Span {
    Span::new(0, 1)
}

/// `nota` of a `ty`-typed path, emitted through the whole leaf.
fn nota_output(ty: Primitive) -> String {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(types.primitive(ty)),
        span: span(),
    };
    let notation = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::FormatCall(interner.intern("§"), vec![argument]),
        ty: None,
        span: span(),
    };
    let statement = HirStatement {
        id: HirId(3),
        kind: HirStatementKind::Expr(notation),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Go leaf emits a nota")
        .code
}

#[test]
fn the_runtime_import_is_absent_when_no_helper_is_spelled() {
    let code = nota_output(Primitive::Int);
    assert!(!code.contains("rt."), "{code}");
    assert!(!code.contains("faber/rt"), "{code}");
}

/// `resolve_def` and `known_def_name` share one lookup order; the only
/// difference is the missing-definition fallback.
#[test]
fn def_name_lookup_agrees_with_the_missing_marker_fallback() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let strukt = radix_hir::HirStruct {
        name: interner.intern("type"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(strukt),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);

    // A top-level name sanitized by `go_function_name` resolves identically.
    assert_eq!(codegen.resolve_def(DefId(1)), "type_");
    assert_eq!(codegen.known_def_name(DefId(1)).as_deref(), Some("type_"));

    // An unknown definition gets the missing marker in one, `None` in the other.
    assert_eq!(codegen.resolve_def(DefId(99)), "/* unresolved_def */");
    assert_eq!(codegen.known_def_name(DefId(99)), None);
}

/// The vector carrier lives in `faber/rt` (T1-G7): the hoisted helper block
/// carries no vector declaration, and no demand flag asks for one.
#[test]
fn vector_carrier_is_not_hoisted_into_the_file() {
    let generated = prepend_runtime_helpers_from_needs("", &GoNeeds::default());
    assert!(!generated.contains("Vector"), "{generated}");
    assert!(!generated.contains("Tensor"), "{generated}");
    assert!(!generated.contains("Sparsa"), "{generated}");
}

// EOT-2W: Go has no per-value import form, so a selective import emits one
// package-level declaration per member. A member the dispatch seam resolved
// to no Go identity must fail closed with a structured issue — never be
// silently elided while its references keep emitting the caller-owned alias.
#[test]
fn selective_import_fails_closed_with_structured_issue() {
    let mut interner = Interner::new();
    let path = interner.intern("norma:consolum");
    let dic = interner.intern("dic");
    let output = interner.intern("output");

    let hir = radix_hir::HirModule {
        items: vec![radix_hir::HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(1),
            def_id: DefId(1),
            kind: radix_hir::HirItemKind::Import(radix_hir::HirImport {
                path,
                visibility: radix_syntax::Visibility::Private,
                items: vec![radix_hir::HirImportItem {
                    def_id: DefId(2),
                    name: dic,
                    alias: Some(output),
                }],
                selective: true,
                target: None,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let types = TypeTable::new();
    let err = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect_err("selective import must fail closed in the Go backend");
    assert!(
        err.args.iter().any(
            |arg| arg.name == "issue" && arg.value == "go_selective_import_unsupported_not_yet"
        ),
        "expected structured go_selective_import_unsupported issue, got: {err:?}"
    );
}

// A selective const import emits the package-level binding its references
// read: the caller-owned alias over the folded interface value.
// A selective console write import emits the shim its call sites call, with
// the std package the shim body spells.
/// GOE-1: a statement-level `adde` on a receiver of a user genus is the
/// user's own method, not the collection or numeric intrinsic.
#[test]
fn user_method_named_adde_emits_ordinary_method_call() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let struct_def = DefId(1);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let strukt = radix_hir::HirStruct {
        name: interner.intern("Tabula"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let receiver = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(3)),
        ty: Some(struct_ty),
        span: span(),
    };
    let call = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern("adde"),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: HirExpression {
                    id: HirId(12),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                    ty: Some(number),
                    span: span(),
                },
                span: span(),
            }],
            None,
        ),
        ty: None,
        span: span(),
    };
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(13),
            kind: HirStatementKind::Expr(call),
            span: span(),
        }],
        None,
        span(),
    );
    let function = HirFunction {
        name: interner.intern("use_it"),
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: DefId(3),
            name: interner.intern("t"),
            ty: struct_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        }],
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(body),
        posture: CallablePosture::SyncFinite,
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
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: struct_def,
                kind: HirItemKind::Struct(strukt),
                span: span(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Function(Box::new(function)),
                span: span(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("a user method named adde emits as an ordinary method call");

    assert!(output.code.contains("t.Adde(4)"), "{}", output.code);
}

#[test]
fn go_identifier_safe_escapes_combining_marks_only() {
    // ASCII and plain letters keep their spelling.
    assert_eq!(super::go_identifier_safe("count_2"), "count_2");
    assert_eq!(super::go_identifier_safe("名前"), "名前");
    // A Devanagari vowel sign (a combining mark) is not a Go identifier
    // character, so it is spelled as an escape.
    assert_eq!(
        super::go_identifier_safe("कि"),
        "कि".replace('ि', "_u093f_")
    );
}

#[test]
fn optional_nullable_union_type_check_accepts_nil() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let opt_int = types.option(int_ty);

    let mut make_output = |positive: bool, target_ty: radix_types::TypeId| {
        let operand = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(DefId(1)),
            ty: Some(opt_int),
            span: span(),
        };
        let check = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::TypeCheck {
                positive,
                expr: Box::new(operand),
                ty: target_ty,
            },
            ty: Some(bool_ty),
            span: span(),
        };
        let notation = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::FormatCall(interner.intern("§"), vec![check]),
            ty: None,
            span: span(),
        };
        let statement = HirStatement {
            id: HirId(4),
            kind: HirStatementKind::Expr(notation),
            span: span(),
        };
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(vec![statement], None, span())),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        GoCodegen::new(&hir, &types, &interner)
            .generate(&hir, &types, &interner)
            .expect("Go leaf emits optional type check")
            .code
    };

    let nullable_pos = make_output(true, opt_int);
    assert!(
        nullable_pos.contains("if v == nil { return true }")
            && nullable_pos.contains("\"math/big\"")
            && !nullable_pos.contains("\"reflect\""),
        "{nullable_pos}"
    );
    let nullable_neg = make_output(false, opt_int);
    assert!(
        nullable_neg.contains("!(func() bool { v := ")
            && nullable_neg.contains("if v == nil { return true }")
            && nullable_neg.contains("\"math/big\""),
        "{nullable_neg}"
    );
    let non_nullable_pos = make_output(true, int_ty);
    assert!(
        non_nullable_pos.contains("if v == nil { return false }")
            && non_nullable_pos.contains("\"math/big\""),
        "{non_nullable_pos}"
    );
}

#[test]
fn union_and_alias_type_checks_record_nested_go_imports() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let instant_ty = types.primitive(Primitive::Instant);
    let none_ty = types.primitive(Primitive::None);
    let list_int_ty = types.intern(Type::Array(int_ty));
    let val_ty = types.primitive(Primitive::Value);

    let int_or_str = types.intern(Type::Union(vec![int_ty, str_ty]));
    let scalar_alias = types.intern(Type::Alias(DefId(90), int_or_str));
    let instant_or_list = types.intern(Type::Union(vec![instant_ty, list_int_ty]));
    let int_or_none_union = types.intern(Type::Union(vec![int_ty, none_ty]));

    let mut emit_check = |target_ty: radix_types::TypeId| {
        let operand = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(DefId(1)),
            ty: Some(val_ty),
            span: span(),
        };
        let check = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::TypeCheck {
                positive: true,
                expr: Box::new(operand),
                ty: target_ty,
            },
            ty: Some(bool_ty),
            span: span(),
        };
        let notation = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::FormatCall(interner.intern("§"), vec![check]),
            ty: None,
            span: span(),
        };
        let statement = HirStatement {
            id: HirId(4),
            kind: HirStatementKind::Expr(notation),
            span: span(),
        };
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(vec![statement], None, span())),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        GoCodegen::new(&hir, &types, &interner)
            .generate(&hir, &types, &interner)
            .expect("Go leaf emits union type check")
            .code
    };

    let scalar_out = emit_check(scalar_alias);
    assert!(
        scalar_out.contains("\"math/big\"")
            && !scalar_out.contains("\"reflect\"")
            && !scalar_out.contains("\"time\""),
        "int ∪ string alias must import math/big only:\n{scalar_out}"
    );

    let instant_list_out = emit_check(instant_or_list);
    assert!(
        instant_list_out.contains("\"time\"")
            && instant_list_out.contains("\"reflect\"")
            && !instant_list_out.contains("\"math/big\""),
        "instant ∪ list<int> must import time and reflect:\n{instant_list_out}"
    );

    let int_none_out = emit_check(int_or_none_union);
    assert!(
        int_none_out.contains("\"math/big\"") && int_none_out.contains("\"reflect\""),
        "union with embedded none member must import math/big and reflect:\n{int_none_out}"
    );
}
