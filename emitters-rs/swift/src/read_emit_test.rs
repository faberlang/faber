//! A bare `lege` read on the Swift target consumes all of stdin to EOF and
//! keeps every newline; the line read is rewritten to `console.read_line()`.

use crate::SwiftCodegen;
use crate::expr::generate_expr;
use crate::needs::collect_swift_needs;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeTable};

fn expression() -> (HirModule, TypeTable, Interner) {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let option = types.option(text);
    let read = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::ReadLine,
        ty: Some(option),
        span: Span::new(0, 1),
    };
    let function = HirFunction {
        name: interner.intern("main"),
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(text),
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![],
            Some(Box::new(read)),
            Span::new(0, 1),
        )),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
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
            def_id: radix_hir::DefId(0),
            kind: HirItemKind::Function(Box::new(function)),
            span: Span::new(0, 1),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    (hir, types, interner)
}

fn emit() -> (String, bool) {
    let (hir, mut types, mut interner) = expression();
    let text = types.primitive(Primitive::String);
    let option = types.option(text);
    let read = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::ReadLine,
        ty: Some(option),
        span: Span::new(0, 1),
    };
    let codegen = SwiftCodegen::new(&hir, &types, &mut interner);
    let needs = collect_swift_needs(&codegen, &hir);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &read, &mut writer).expect("read expression emits");
    (writer.finish(), needs.imports.foundation)
}

#[test]
fn read_all_consumes_stdin_to_eof_and_needs_foundation() {
    let (code, foundation) = emit();
    assert!(code.contains("readDataToEndOfFile()"), "{code}");
    assert!(code.contains("data.isEmpty ? nil :"), "{code}");
    assert!(foundation, "FileHandle is Foundation");
}
