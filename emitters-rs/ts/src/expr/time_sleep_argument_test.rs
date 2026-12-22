use super::*;
use radix_hir::HirId;
use radix_lexer::{Interner, Span};

#[test]
fn await_stays_outside_both_sleep_closures() {
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let interner = Interner::new();
    let codegen = TsCodegen::new(&program, &types, &interner);
    let span = Span::new(0, 1);
    let argument = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        span,
        expr: HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Await(Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: None,
                span,
            })),
            ty: None,
            span,
        },
    };
    for asynchronous in [false, true] {
        let mut writer = CodeWriter::new();
        write_time_sleep(&codegen, &argument, asynchronous, &mut writer).expect("sleep codegen");
        let code = writer.finish();
        assert!(code.ends_with("})(await 0)"), "{code}");
        assert_eq!(code.matches("await ").count(), 1, "{code}");
        assert_eq!(code.starts_with("(async "), asynchronous, "{code}");
    }
}
