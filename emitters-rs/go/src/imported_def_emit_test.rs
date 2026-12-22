//! need 854ff203 (Go half): an imported interface type and an imported genus
//! literal resolve to their same-package Go names.
//!
//! The Go package flattens every module into one `package main`, so the entry
//! file names an imported `implendum`/`genus` by its bare exported name and a
//! sibling module file declares it. The leaf cannot see the sibling HIR, so
//! the dispatch seam registers the cross-file `DefId`s. An unregistered def
//! fails emission closed with a named diagnostic instead of the
//! `/* unresolved_def */` placeholder comment.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirLocal, HirModule, HirObjectField, HirObjectKey, HirParam, HirParamMode,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, Type, TypeId, TypeTable};

const FIGURABLE: DefId = DefId(50);
const CIRCLE: DefId = DefId(51);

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

struct Fixture {
    interner: Interner,
    types: TypeTable,
    figurable_name: Symbol,
    circle_name: Symbol,
    hir: HirModule,
}

/// `functio render(shapes.Figurable f) → text { "" }` plus
/// `let shapes.Circle c ← shapes.Circle { radius = 25 }`, with neither
/// declaration present in this unit (mirrors `corpus/product/contract-import`).
fn fixture() -> Fixture {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let figurable = types.intern(Type::Interface(FIGURABLE));
    let circle = types.intern(Type::Struct(CIRCLE));
    let figurable_name = interner.intern("Figurable");
    let circle_name = interner.intern("Circle");

    let render = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(52),
        kind: HirItemKind::Function(Box::new(HirFunction {
            cli_args: None,
            name: interner.intern("render"),
            type_params: Vec::new(),
            params: vec![HirParam {
                def_id: DefId(53),
                name: interner.intern("f"),
                ty: figurable,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: span(),
            }],
            ret_ty: Some(text),
            err_ty: None,
            body: Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(expr(
                    2,
                    HirExpressionKind::Literal(HirLiteral::String(interner.intern(""))),
                    text,
                ))),
                span(),
            )),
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
        })),
        span: span(),
    };

    let literal = expr(
        10,
        HirExpressionKind::Ascribe {
            source: Box::new(expr(11, HirExpressionKind::Path(CIRCLE), circle)),
            target: circle,
            entries: Some(vec![HirObjectField {
                key: HirObjectKey::Ident(interner.intern("radius")),
                value: Some(expr(
                    12,
                    HirExpressionKind::Literal(HirLiteral::Int(25)),
                    number,
                )),
            }]),
        },
        circle,
    );
    let local = HirStatement {
        id: HirId(20),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(54),
            name: interner.intern("c"),
            ty: Some(circle),
            init: Some(literal),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };

    let hir = HirModule {
        items: vec![render],
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    Fixture {
        interner,
        types,
        figurable_name,
        circle_name,
        hir,
    }
}

/// Emit the fixture, optionally registering the cross-file defs the way the
/// package dispatch seam does before the entry unit is emitted.
fn emit(fx: &Fixture, register: bool) -> Result<String, CodegenError> {
    let mut codegen = GoCodegen::new(&fx.hir, &fx.types, &fx.interner);
    if register {
        codegen.register_external_def(FIGURABLE, fx.figurable_name);
        codegen.register_external_def(CIRCLE, fx.circle_name);
    }
    codegen
        .generate(&fx.hir, &fx.types, &fx.interner)
        .map(|output| output.code)
}

/// An unresolved def is a named codegen failure, never a placeholder comment.
///
/// This test fails on the pre-fix leaf: emission returns `Ok` and the output
/// contains `/* unresolved_def */`.
#[test]
fn unresolved_imported_defs_fail_emission_with_named_diagnostic() {
    let fx = fixture();
    let err = emit(&fx, false).expect_err("an unresolved imported def must fail emission");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "go_unresolved_defid"),
        "expected named go_unresolved_defid issue, got: {err:?}"
    );
}

/// A direct `generate_item` call — the residual CLI path in `radix-module` —
/// records the unresolved def for the caller to drain rather than returning
/// it, and taking it clears the buffer exactly once.
#[test]
fn generate_item_defers_unresolved_def_until_taken_once() {
    let fx = fixture();
    let codegen = GoCodegen::new(&fx.hir, &fx.types, &fx.interner);
    let mut writer = CodeWriter::new();
    codegen
        .generate_item(&fx.hir.items[0], &mut writer)
        .expect("a type-position miss is deferred, not returned from generate_item");
    assert!(
        codegen.take_deferred_error().is_some(),
        "generate_item must record the unresolved imported def"
    );
    assert!(
        codegen.take_deferred_error().is_none(),
        "taking the deferred error must drain it"
    );
}
