//! Target-native imports on the Go backend: the aliased header line, verbatim
//! member and method emit, the scalar doors, and the refusals by issue
//! identity.
//!
//! `import go "math" let m` binds the program to the go target: the header
//! carries `m "math"`, `m.Pi` and `m.Sqrt(2.0)` emit verbatim (Go's own
//! compiler statically checks them under the same trust law), and a store of
//! such a value into a scalar slot goes through the reflect-based `faberDoor*`
//! helpers.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirImport,
    HirImportItem, HirItem, HirItemKind, HirLiteral, HirLocal, HirModule, HirStatement,
    HirStatementKind, HirStoreKind, HirStoreSite,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

/// `import go "path" let name` with one namespace binding.
fn target_import(path: &str, name: &str, binding: DefId, interner: &mut Interner) -> HirItem {
    let target = interner.intern("go");
    let path = interner.intern(path);
    let name = interner.intern(name);
    HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Import(HirImport {
            path,
            visibility: radix_syntax::Visibility::Private,
            items: vec![HirImportItem {
                def_id: binding,
                name,
                alias: None,
            }],
            selective: false,
            target: Some(target),
        }),
        span: span(),
    }
}

fn format_of(interner: &mut Interner, value: HirExpression, id: u32) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr(
            id + 1,
            HirExpressionKind::FormatCall(interner.intern("§"), vec![value]),
            None,
        )),
        span: span(),
    }
}

/// A member read `m.Member` on a target-native binding.
fn target_member(binding: DefId, member: &str, interner: &mut Interner, id: u32) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Field(Box::new(path_ref(binding, id - 1)), interner.intern(member)),
        None,
    )
}

/// A method call `m.Method(arg)` on a target-native binding; the receiver is
/// target-rooted, so the call emits verbatim Go.
fn target_method(
    binding: DefId,
    method: &str,
    arg: HirExpression,
    interner: &mut Interner,
    id: u32,
) -> HirExpression {
    expr(
        id,
        HirExpressionKind::MethodCall(
            Box::new(path_ref(binding, id - 1)),
            interner.intern(method),
            Vec::new(),
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: arg,
                span: span(),
            }],
            None,
        ),
        None,
    )
}

/// `let name: ty ← init` as an implicit store conversion node.
fn door_store(
    interner: &mut Interner,
    name: &str,
    def_id: DefId,
    ty: radix_types::TypeId,
    init: HirExpression,
    stmt_id: u32,
) -> HirStatement {
    let name = interner.intern(name);
    HirStatement {
        id: HirId(stmt_id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: Some(HirExpression {
                id: HirId(stmt_id + 400),
                kind: HirExpressionKind::Conversion {
                    route: None,
                    source: Box::new(init),
                    target: HirConversionTarget::Type(ty),
                    params: Vec::new(),
                    recovery: None,
                    implicit: Some(HirStoreSite {
                        kind: HirStoreKind::Declaration,
                        slot: Some(name),
                        inferred_from: None,
                        inferred_text: None,
                    }),
                },
                ty: Some(ty),
                span: span(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    }
}

fn issue_of(err: &CodegenError) -> String {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .unwrap_or_default()
}

/// The aliased import line and the verbatim member read: `import go "math"
/// let m` + `print m.Pi` emits `m "math"` and `fmt.Sprintf(\"%v\", m.Pi)`, with no
/// `map[string]any` dynamic arm.
#[test]
fn target_import_emits_aliased_line_and_verbatim_member() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let binding = DefId(2);
    let import = target_import("math", "m", binding, &mut interner);
    let pi = expr(
        30,
        HirExpressionKind::Field(Box::new(path_ref(binding, 29)), interner.intern("Pi")),
        Some(ignotum),
    );
    let hir = HirModule {
        items: vec![import],
        entry: Some(HirBlock::simple(
            vec![format_of(&mut interner, pi, 31)],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("the go target emits its own target-native import")
        .code;
    assert!(code.contains("m \"math\""), "aliased import line: {code}");
    assert!(
        code.contains("fmt.Sprintf(\"%v\", m.Pi)"),
        "verbatim member read under the alias: {code}"
    );
    assert!(
        !code.contains("map[string]any"),
        "no dynamic map arm for a target-rooted member: {code}"
    );
}

/// Each scalar door wraps the rooted source at its implicit store: f64 keeps
/// the door bare, the integer door truncates through the i64 door, and the
/// text and bool doors name their helpers.
#[test]
fn scalar_doors_wrap_the_rooted_source() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let fractus = types.primitive(Primitive::Float);
    let numerus = types.primitive(Primitive::Int);
    let textus = types.primitive(Primitive::String);
    let bivalens = types.primitive(Primitive::Bool);
    let binding = DefId(2);
    let import = target_import("math", "m", binding, &mut interner);

    let two = expr(
        40,
        HirExpressionKind::Literal(HirLiteral::Float(2.0)),
        Some(fractus),
    );
    let sqrt = target_method(binding, "Sqrt", two, &mut interner, 41);
    let root = door_store(&mut interner, "root", DefId(10), fractus, sqrt, 50);
    let val = target_member(binding, "Val", &mut interner, 61);
    let count = door_store(&mut interner, "count", DefId(11), numerus, val, 60);
    let name = target_member(binding, "Name", &mut interner, 71);
    let label = door_store(&mut interner, "label", DefId(12), textus, name, 70);
    let ok = target_member(binding, "Ok", &mut interner, 81);
    let flag = door_store(&mut interner, "flag", DefId(13), bivalens, ok, 80);
    let hir = HirModule {
        items: vec![import],
        entry: Some(HirBlock::simple(
            vec![root, count, label, flag],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("the go target emits the scalar doors")
        .code;
    assert!(
        code.contains("faberDoorFloat64(m.Sqrt("),
        "the f64 door takes the verbatim call: {code}"
    );
    assert!(
        code.contains("int(faberDoorInt(m.Val))"),
        "the integer door truncates through the i64 door at its store: {code}"
    );
    assert!(
        code.contains("faberDoorString(m.Name)"),
        "the text door: {code}"
    );
    assert!(
        code.contains("faberDoorBool(m.Ok)"),
        "the bool door: {code}"
    );
    assert!(
        code.contains("func faberDoorFloat64(") && code.contains("func faberDoorInt("),
        "the door helpers are emitted once through GoNeeds: {code}"
    );
    assert!(
        code.contains("\"reflect\""),
        "door helpers need reflect: {code}"
    );
}

/// An alias the body never references emits as `_ "path"` so Go's
/// unused-import rule cannot reject the file.
#[test]
fn unreferenced_target_import_alias_emits_as_underscore() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let binding = DefId(2);
    let import = target_import("math", "m", binding, &mut interner);
    let hir = HirModule {
        items: vec![import],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("an unreferenced target import still emits")
        .code;
    assert!(code.contains("_ \"math\""), "unused alias as `_`: {code}");
}

/// A selective target import has no Go import syntax and is refused by name.
#[test]
fn selective_target_import_is_refused_by_name() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let target = interner.intern("go");
    let path = interner.intern("math");
    let name = interner.intern("Sqrt");
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: radix_syntax::Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(2),
                    name,
                    alias: None,
                }],
                selective: true,
                target: Some(target),
            }),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let err = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect_err("a selective target import is refused");
    assert_eq!(issue_of(&err), "go_target_import_selection_unsupported");
}

/// A specifier that could not be a quoted import line is not an identity.
#[test]
fn malformed_target_import_path_is_refused_by_name() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let binding = DefId(2);
    let import = target_import("my module", "m", binding, &mut interner);
    let hir = HirModule {
        items: vec![import],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let err = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect_err("a specifier with whitespace is refused");
    assert_eq!(issue_of(&err), "go_target_import_identity_missing");
}

/// In a module with target imports, member access on a dynamic value that is
/// not target-rooted is refused by name — it can never be statically checked.
#[test]
fn untyped_member_off_a_rooted_chain_is_refused() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let binding = DefId(2);
    let import = target_import("math", "m", binding, &mut interner);
    // A plain dynamic local (`let v ← json`-shaped): ignotum, not rooted.
    let local = interner.intern("v");
    let declare = HirStatement {
        id: HirId(90),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(20),
            name: local,
            ty: Some(ignotum),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let read = expr(
        92,
        HirExpressionKind::Field(
            Box::new(expr(91, HirExpressionKind::Path(DefId(20)), Some(ignotum))),
            interner.intern("key"),
        ),
        Some(ignotum),
    );
    let hir = HirModule {
        items: vec![import],
        entry: Some(HirBlock::simple(
            vec![declare, format_of(&mut interner, read, 93)],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let err = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect_err("a non-rooted dynamic member read is refused in a target module");
    assert_eq!(issue_of(&err), "go_target_value_untyped_member");
}

/// The method-call neighbour: a dynamic receiver that is not target-rooted is
/// refused by the same issue, while a rooted receiver emits verbatim Go.
#[test]
fn untyped_method_call_off_a_rooted_chain_is_refused() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let numerus = types.primitive(Primitive::Int);
    let binding = DefId(2);
    let import = target_import("math", "m", binding, &mut interner);
    let local = interner.intern("v");
    let declare = HirStatement {
        id: HirId(90),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(20),
            name: local,
            ty: Some(ignotum),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let call = expr(
        92,
        HirExpressionKind::MethodCall(
            Box::new(expr(91, HirExpressionKind::Path(DefId(20)), Some(ignotum))),
            interner.intern("count"),
            Vec::new(),
            Vec::new(),
            None,
        ),
        Some(numerus),
    );
    let hir = HirModule {
        items: vec![import],
        entry: Some(HirBlock::simple(
            vec![declare, format_of(&mut interner, call, 93)],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let err = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect_err("a non-rooted dynamic method call is refused in a target module");
    assert_eq!(issue_of(&err), "go_target_value_untyped_member");
}

/// A target-rooted path references the alias verbatim.
fn path_ref(binding: DefId, id: u32) -> HirExpression {
    expr(id, HirExpressionKind::Path(binding), None)
}
