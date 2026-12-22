//! Defensive conversion refusal tests.
use super::*;
use radix_hir::HirId;
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

#[test]
fn unsupported_text_conversion_refusals_use_english_conversion_label() {
    // The planner currently declines these rows before write_text_plan;
    // exercise its defensive refusal directly for all three source kinds.
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let interner = Interner::new();
    let codegen = PythonCodegen::new(&hir, &types, &interner);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: None,
        span: Span::new(0, 1),
    };
    for kind in [Source::Text, Source::Valor, Source::Nil] {
        let mut writer = CodeWriter::new();
        let err = write_text_plan(&codegen, &source, kind, &mut writer)
            .expect_err("unsupported text conversion must be refused");
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "construct" && arg.value == "conversion"),
            "{err:?}"
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "python_target_unsupported_not_yet"),
            "{err:?}"
        );
    }
}
