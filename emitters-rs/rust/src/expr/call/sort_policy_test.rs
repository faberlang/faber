use super::*;
use crate::expr::{ExprEmitPolicy, HirExpressionKind, HirLiteral, Primitive};
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit_topk(primitive: Primitive, descending: bool) -> String {
    let interner = Interner::new();
    let mut types = radix_types::TypeTable::new();
    let elem = types.primitive(primitive);
    let list = types.array(elem);
    let int = types.primitive(Primitive::Int);
    let span = Span::new(0, 1);
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(list),
        span,
    };
    let count = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
        ty: Some(int),
        span,
    };
    let program = empty_program();
    let codegen = RustCodegen::new(&program, &interner);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_list_topk(&mut emitter, &receiver, elem, &count, descending).unwrap();
    writer.finish()
}

fn emit_argsort(primitive: Primitive, descending: bool) -> String {
    let interner = Interner::new();
    let mut types = radix_types::TypeTable::new();
    let elem = types.primitive(primitive);
    let list = types.array(elem);
    let span = Span::new(0, 1);
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(list),
        span,
    };
    let program = empty_program();
    let codegen = RustCodegen::new(&program, &interner);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_list_argsort(&mut emitter, &receiver, elem, descending).unwrap();
    writer.finish()
}

#[test]
fn topk_keeps_closure_params_fixed_and_swaps_only_operands() {
    for (primitive, compare) in [(Primitive::Int, "cmp"), (Primitive::Float, "total_cmp")] {
        let desc = emit_topk(primitive, true);
        let expected_desc = format!(".sort_by(|&a, &b| t0[b].{compare}(&t0[a]));");
        assert!(desc.contains(&expected_desc), "{desc}");
        assert!(!desc.contains("|&b, &a|"), "{desc}");

        let asc = emit_topk(primitive, false);
        let expected_asc = format!(".sort_by(|&a, &b| t0[a].{compare}(&t0[b]));");
        assert!(asc.contains(&expected_asc), "{asc}");
    }
}

#[test]
fn argsort_keeps_closure_params_fixed_and_swaps_only_operands() {
    for (primitive, compare) in [(Primitive::Int, "cmp"), (Primitive::Float, "total_cmp")] {
        let desc = emit_argsort(primitive, true);
        let expected_desc = format!(".sort_by(|&a, &b| t0[b].{compare}(&t0[a]));");
        assert!(desc.contains(&expected_desc), "{desc}");
        assert!(!desc.contains("|&b, &a|"), "{desc}");

        let asc = emit_argsort(primitive, false);
        let expected_asc = format!(".sort_by(|&a, &b| t0[a].{compare}(&t0[b]));");
        assert!(asc.contains(&expected_asc), "{asc}");
    }
}
