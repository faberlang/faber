//! A raw `main args <name>` entry binds the program arguments before the body.
//!
//! The HIR carries the binding as a runtime-provided local with no
//! initializer, so the Go entry must give it the process arguments itself: a
//! bare `var args []string` is never assigned and a program that prints its
//! arguments prints an empty list.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, Primitive, TypeTable};

fn emit_entry_with_args(initialized: bool) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let args_ty = types.array(text);
    let args = interner.intern("args");
    let bind = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(1),
            name: args,
            ty: Some(args_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: initialized,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 1),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![bind], None, Span::new(0, 1))),
        entry_annotations: Vec::new(),
        entry_args_name: initialized.then_some(args),
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Go emits the raw entry args binding")
        .code
}

#[test]
fn an_ordinary_uninitialized_local_is_left_alone() {
    let code = emit_entry_with_args(false);

    assert!(
        code.contains("var l_args []string"),
        "only the runtime-provided entry binding gets an initializer:\n{code}"
    );
    assert!(
        !code.contains("os.Args"),
        "an ordinary local never reads the process arguments:\n{code}"
    );
}
