//! Binding-name sanitizer tests for the Go backend.
//!
//! Reserved Go keywords, predeclared identifiers, and package aliases must
//! share one spelling in declarations and path references.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirConst, HirEnum, HirExpression, HirExpressionKind, HirField, HirFunction, HirId,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirParam, HirParamMode, HirStatement,
    HirStatementKind, HirStruct, HirTypeParam, HirTypeParamConstraint, HirVariant,
};
use radix_lexer::Span;
use radix_syntax::CallablePosture;
use radix_types::{Primitive, Type};

fn span() -> Span {
    Span::new(0, 1)
}

#[test]
fn target_reserved_binding_keeps_go_type_names_reachable() {
    let mut interner = Interner::new();
    let name = interner.intern("int");
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let def_id = DefId(1);
    let init = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(number),
        span: span(),
    };
    let local = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(number),
            init: Some(init),
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let value = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(def_id),
        ty: Some(number),
        span: span(),
    };
    let print = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(5),
            kind: HirExpressionKind::FormatCall(interner.intern("§"), vec![value]),
            ty: None,
            span: span(),
        }),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local, print], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("target-safe Go binding emits");

    assert!(output.code.contains("l_int := 0"), "{}", output.code);
    assert!(
        output.code.contains("fmt.Sprintf(\"%v\", l_int)"),
        "{}",
        output.code
    );
    assert!(!output.code.contains("int_ := 0"), "{}", output.code);
}

#[test]
fn package_aliases_and_predeclared_types_are_target_reserved() {
    assert_eq!(go_binding_name("map"), "map_");
    assert_eq!(go_binding_name("int"), "int_");
    assert_eq!(go_binding_name("fmt"), "fmt_");
    assert_eq!(go_binding_name("numeri"), "numeri");
}

/// A package-level `init` cannot take parameters or a result, and `main` is
/// the program entry: a Faber function of either name is renamed.
#[test]
fn init_and_main_are_target_reserved() {
    assert_eq!(go_binding_name("init"), "init_");
    assert_eq!(go_binding_name("main"), "main_");
}

#[test]
fn every_imported_package_name_and_the_runtime_package_are_reserved() {
    for (path, package) in GO_IMPORT_PACKAGES {
        assert_eq!(
            go_binding_name(package),
            format!("{package}_"),
            "binding named after the package of import `{path}` must escape"
        );
    }
    for package in [
        "reflect", "runtime", "bits", "binary", "utf8", "atomic", "sync", "rt",
    ] {
        assert_eq!(go_binding_name(package), format!("{package}_"));
    }
}

#[test]
fn every_emittable_import_path_has_its_package_in_the_table() {
    let mut paths: Vec<&str> = Vec::new();
    for source in [include_str!("go_needs.rs")] {
        for line in source.lines() {
            let mut rest = line;
            while let Some(at) = rest.find("require_import(\"") {
                rest = &rest[at + "require_import(\"".len()..];
                if let Some(end) = rest.find('"') {
                    paths.push(&rest[..end]);
                }
            }
        }
    }
    paths.push(radix_codegen_shared::runtime_api::GO_RUNTIME_IMPORT);
    assert!(paths.len() > GO_IMPORT_PACKAGES.len(), "scan found calls");
    for path in paths {
        assert!(
            GO_IMPORT_PACKAGES.iter().any(|(import, _)| *import == path),
            "import `{path}` has no package name in GO_IMPORT_PACKAGES"
        );
    }
}

#[test]
fn target_reserved_parameter_uses_one_spelling_in_signature_and_body() {
    let mut interner = Interner::new();
    let function_name = interner.intern("identity");
    let parameter_name = interner.intern("map");
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let map_ty = types.map(text, number);
    let parameter_def = DefId(2);
    let value = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(parameter_def),
        ty: Some(map_ty),
        span: span(),
    };
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(11),
            kind: HirStatementKind::Return(Some(value)),
            span: span(),
        }],
        None,
        span(),
    );
    let function = HirFunction {
        name: function_name,
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: parameter_def,
            name: parameter_name,
            ty: map_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        }],
        cli_args: None,
        ret_ty: Some(map_ty),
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
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(12),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(function)),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("target-safe Go parameter emits");

    assert!(
        output
            .code
            .contains("func identity(p_map map[string]int) map[string]int"),
        "{}",
        output.code
    );
    assert!(output.code.contains("return p_map"), "{}", output.code);
}

#[test]
fn target_reserved_top_level_function_gets_suffixed() {
    let mut interner = Interner::new();
    let function_name = interner.intern("range");
    let types = TypeTable::new();
    let function = HirFunction {
        name: function_name,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: None,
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
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(function)),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("target-safe Go function name emits");

    assert!(output.code.contains("func range_()"), "{}", output.code);
    assert!(!output.code.contains("func range("), "{}", output.code);
}

#[test]
fn target_reserved_generic_type_parameter_keeps_its_nonbinding_escape() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let name = interner.intern("type");
    let parameter_type = types.intern(Type::Param(name));
    let strukt = HirStruct {
        name: interner.intern("Generic"),
        type_params: vec![HirTypeParam {
            domain: None,
            def_id: DefId(2),
            kind: radix_syntax::GenericParamKind::Type,
            name,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        }],
        fields: vec![HirField {
            def_id: DefId(3),
            name: interner.intern("value"),
            ty: parameter_type,
            modifier: None,
            sponte: false,
            annotations: Vec::new(),
            init: None,
            span: span(),
        }],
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

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("target-safe Go type parameter emits");

    assert!(
        output.code.contains("type Generic[type_ any] struct"),
        "{}",
        output.code
    );
    assert!(output.code.contains("Value type_"), "{}", output.code);
}

#[test]
fn target_reserved_top_level_types_get_suffixed() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let strukt = HirStruct {
        name: interner.intern("type"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let enum_item = HirEnum {
        name: interner.intern("map"),
        type_params: Vec::new(),
        commune_fields: Vec::new(),
        variants: vec![HirVariant {
            def_id: DefId(2),
            name: interner.intern("chan"),
            fields: Vec::new(),
            span: span(),
        }],
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Struct(strukt),
                span: span(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(3),
                def_id: DefId(3),
                kind: HirItemKind::Enum(enum_item),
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
        .expect("target-safe Go type names emit");

    assert!(output.code.contains("type type_ struct"), "{}", output.code);
    assert!(!output.code.contains("type type struct"), "{}", output.code);
    assert!(
        output.code.contains("type map_ interface"),
        "{}",
        output.code
    );
    assert!(output.code.contains("type chan_ struct"), "{}", output.code);
    assert!(
        !output.code.contains("type map interface"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("func (chan_) ismap_() {}"),
        "{}",
        output.code
    );
    assert!(
        output
            .code
            .contains("func (chan_) Error() string { return \"chan_\" }"),
        "{}",
        output.code
    );
}

#[test]
fn target_reserved_data_spellings_are_preserved() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let strukt = HirStruct {
        name: interner.intern("record"),
        type_params: Vec::new(),
        fields: vec![
            HirField {
                def_id: DefId(2),
                name: interner.intern("type"),
                ty: number,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            },
            HirField {
                def_id: DefId(3),
                name: interner.intern("range"),
                ty: number,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            },
        ],
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let constant = HirConst {
        name: interner.intern("caption"),
        ty: None,
        value: HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Literal(HirLiteral::String(interner.intern("type"))),
            ty: Some(text),
            span: span(),
        },
        mutable: false,
        is_await: false,
        statica: None,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Struct(strukt),
                span: span(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(5),
                def_id: DefId(5),
                kind: HirItemKind::Constant(constant),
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
        .expect("target-safe Go data spellings emit");

    // Struct field spellings are exported data, not declaration names: a field
    // named `type` or `range` stays capitalized, never suffixed.
    assert!(output.code.contains("Type int"), "{}", output.code);
    assert!(output.code.contains("Range int"), "{}", output.code);
    // String literal payloads keep their data spelling untouched.
    assert!(
        output.code.contains("var caption = \"type\""),
        "{}",
        output.code
    );
}

#[test]
fn target_reserved_struct_reference_matches_declaration() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let struct_def = DefId(1);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let strukt = HirStruct {
        name: interner.intern("type"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let function = HirFunction {
        name: interner.intern("build"),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(struct_ty),
        err_ty: None,
        body: None,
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
        .expect("target-safe Go struct reference emits");

    // Declaration and type-reference must share the suffixed spelling; a raw
    // `type` in the return type would not compile against `type type_ struct`.
    assert!(output.code.contains("type type_ struct"), "{}", output.code);
    assert!(
        output
            .code
            .lines()
            .any(|line| line.trim() == "func build() *type_"),
        "{}",
        output.code
    );
    assert!(
        !output
            .code
            .lines()
            .any(|line| line.trim() == "func build() *type"),
        "{}",
        output.code
    );
}

#[test]
fn target_reserved_function_reference_matches_declaration() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let function_def = DefId(2);
    let callee = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(function_def),
        ty: None,
        span: span(),
    };
    let call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::new(), None),
        ty: None,
        span: span(),
    };
    let call_stmt = HirStatement {
        id: HirId(3),
        kind: HirStatementKind::Expr(call),
        span: span(),
    };
    let range_function = HirFunction {
        name: interner.intern("range"),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: None,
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
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(4),
            def_id: function_def,
            kind: HirItemKind::Function(Box::new(range_function)),
            span: span(),
        }],
        entry: Some(HirBlock::simple(vec![call_stmt], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("target-safe Go function reference emits");

    // Declaration and call-site reference must share the suffixed spelling; a
    // raw `range()` call would not compile against `func range_()`.
    assert!(output.code.contains("func range_()"), "{}", output.code);
    assert!(
        output.code.lines().any(|line| line.trim() == "range_()"),
        "{}",
        output.code
    );
    assert!(!output.code.contains("range()"), "{}", output.code);
}

#[test]
fn distinct_non_ascii_function_names_get_distinct_go_identifiers() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    // Each name transliterates to the same ASCII stem (`proba`) because no
    // ASCII character survives; they must still emit three Go identifiers.
    let names = ["ต้อนรับ", "สอบผ่าน", "นับคะแนน"];
    let mut items = Vec::new();
    let mut calls = Vec::new();
    for (idx, name) in names.iter().enumerate() {
        let def_id = DefId(10 + idx as u32);
        let function = HirFunction {
            name: interner.intern(name),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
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
        items.push(HirItem {
            annotations: Vec::new(),
            id: HirId(100 + idx as u32),
            def_id,
            kind: HirItemKind::Function(Box::new(function)),
            span: span(),
        });
        let callee = HirExpression {
            id: HirId(200 + idx as u32),
            kind: HirExpressionKind::Path(def_id),
            ty: None,
            span: span(),
        };
        let call = HirExpression {
            id: HirId(300 + idx as u32),
            kind: HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::new(), None),
            ty: None,
            span: span(),
        };
        calls.push(HirStatement {
            id: HirId(400 + idx as u32),
            kind: HirStatementKind::Expr(call),
            span: span(),
        });
    }
    let hir = HirModule {
        items,
        entry: Some(HirBlock::simple(calls, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("non-ASCII function names emit");

    let declared: Vec<&str> = output
        .code
        .lines()
        .filter_map(|line| line.trim().strip_prefix("func proba_"))
        .map(|rest| rest.split('(').next().unwrap_or(rest))
        .collect();
    assert_eq!(declared.len(), 3, "{}", output.code);
    let unique: BTreeSet<&str> = declared.iter().copied().collect();
    assert_eq!(unique.len(), 3, "{}", output.code);
    // Every declaration is also referenced by a call at its own spelling.
    for suffix in &declared {
        let call = format!("proba_{suffix}()");
        assert!(
            output.code.lines().any(|line| line.trim() == call),
            "{}",
            output.code
        );
    }
}
