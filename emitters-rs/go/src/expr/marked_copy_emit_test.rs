//! Value-side `b ← copy c`: a list takes a fresh backing array, unmarked
//! assignment shares, and a genus whose fields are unknown to the emitter is
//! refused by name (a struct assignment would share slice and map fields).

use super::*;
use crate::GoCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirArgMarker, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

fn expr(kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn assign_result(
    ty: radix_types::TypeId,
    types: &TypeTable,
    marked: bool,
) -> Result<String, radix_codegen_shared::CodegenError> {
    let interner = Interner::new();
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&program, types, &interner);
    let source = expr(HirExpressionKind::Path(DefId(2)), Some(ty));
    let value = if marked {
        expr(
            HirExpressionKind::Marked {
                marker: HirArgMarker::Copy,
                expr: Box::new(source),
            },
            Some(ty),
        )
    } else {
        source
    };
    let assign = expr(
        HirExpressionKind::Assign(
            Box::new(expr(HirExpressionKind::Path(DefId(1)), Some(ty))),
            Box::new(value),
        ),
        Some(ty),
    );
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &assign, &mut writer)?;
    Ok(writer.finish())
}

fn assign_text(ty: radix_types::TypeId, types: &TypeTable, marked: bool) -> String {
    assign_result(ty, types, marked).expect("assign emits")
}

#[test]
fn marked_copy_assignment_of_a_genus_of_unknown_shape_is_refused_by_name() {
    let mut types = TypeTable::new();
    let genus = types.intern(Type::Struct(DefId(9)));
    let err = assign_result(genus, &types, true).expect_err("no field catalog, no copy recipe");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "go_copy_unsupported_not_yet"),
        "{err:?}"
    );
    let plain = assign_text(genus, &types, false);
    assert!(
        !plain.contains("func("),
        "unmarked assignment shares: {plain}"
    );
}
