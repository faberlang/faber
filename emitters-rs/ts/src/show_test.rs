use super::*;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::HirModule;
use radix_lexer::Interner;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn f32_tensor_uses_member_show_with_shortest_f32_display() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.primitive(Primitive::Float);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let f32_tensor = types.tensor_with_shape(f32_ty, shape);
    let f64_tensor = types.tensor_with_shape(f64_ty, shape);
    let i32_tensor = types.tensor_with_shape(i32_ty, shape);
    let nullable_f32_tensor = types.option(f32_tensor);

    let program = empty_program();
    let codegen = TsCodegen::new(&program, &types, &interner);

    assert!(needs_member_show(f32_tensor, &codegen));
    assert!(needs_top_level_member_show(f32_tensor, &codegen));
    assert!(needs_top_level_member_show(nullable_f32_tensor, &codegen));
    assert!(!needs_member_show(f64_tensor, &codegen));
    assert!(!needs_top_level_member_show(f64_tensor, &codegen));
    assert!(!needs_member_show(i32_tensor, &codegen));
    assert!(!needs_top_level_member_show(i32_tensor, &codegen));

    let mut writer = CodeWriter::new();
    write_member_show(&codegen, "__o", f32_tensor, 0, &mut writer);
    let emitted = writer.finish();
    assert!(emitted.contains("__o.data.map("), "emitted: {emitted}");
    assert!(emitted.contains("Math.fround("), "emitted: {emitted}");

    let mut nullable_writer = CodeWriter::new();
    write_member_show(
        &codegen,
        "__o",
        nullable_f32_tensor,
        0,
        &mut nullable_writer,
    );
    let nullable_emitted = nullable_writer.finish();
    assert!(
        nullable_emitted.contains("__o === null || __o === undefined"),
        "emitted: {nullable_emitted}"
    );
    assert!(
        nullable_emitted.contains("__o.data.map("),
        "emitted: {nullable_emitted}"
    );
}

#[test]
fn f32_bounded_list_uses_member_show_with_shortest_f32_display() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let capacity = types.intern_index(IndexExpr::Literal(4));
    let bounded_f32_list = types.bounded_array(f32_ty, capacity);

    let program = empty_program();
    let codegen = TsCodegen::new(&program, &types, &interner);

    assert!(needs_member_show(bounded_f32_list, &codegen));
    assert!(needs_top_level_member_show(bounded_f32_list, &codegen));

    let mut writer = CodeWriter::new();
    write_member_show(&codegen, "__o", bounded_f32_list, 0, &mut writer);
    let emitted = writer.finish();
    assert!(emitted.contains("__o.map("), "emitted: {emitted}");
    assert!(emitted.contains("Math.fround("), "emitted: {emitted}");
}

#[test]
fn f32_matrix_uses_member_show_with_shortest_f32_display() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.primitive(Primitive::Float);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
    let f32_matrix = types.matrix_with_shape(f32_ty, shape);
    let f64_matrix = types.matrix_with_shape(f64_ty, shape);

    let program = empty_program();
    let codegen = TsCodegen::new(&program, &types, &interner);

    assert!(needs_member_show(f32_matrix, &codegen));
    assert!(needs_top_level_member_show(f32_matrix, &codegen));
    assert!(!needs_member_show(f64_matrix, &codegen));
    assert!(!needs_top_level_member_show(f64_matrix, &codegen));

    let mut writer = CodeWriter::new();
    write_member_show(&codegen, "__o", f32_matrix, 0, &mut writer);
    let emitted = writer.finish();
    assert!(emitted.contains(".shape[0]"), "emitted: {emitted}");
    assert!(emitted.contains(".data.slice("), "emitted: {emitted}");
    assert!(emitted.contains("Math.fround("), "emitted: {emitted}");
}
