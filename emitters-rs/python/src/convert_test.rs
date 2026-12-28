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

#[test]
fn conversion_assignment_local_radices_and_recovery() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{DefId, HirBlock, HirLocal, HirLocalSize, HirStatement, HirStatementKind};
    use radix_types::{NumericWidth, Primitive};

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let span = Span::new(0, 1);
    let expr = |id, kind, ty| HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span,
    };
    let mut statements = Vec::new();
    for (n, (name, value, hint, base)) in [
        ("hx", "ff", "hex", 16),
        ("bn", "101", "bin", 2),
        ("oc", "77", "oct", 8),
        ("bad", "zz", "hex", 16),
    ]
    .into_iter()
    .enumerate()
    {
        let def = DefId(20 + n as u32);
        let name = interner.intern(name);
        let value = interner.intern(value);
        let hint = interner.intern(hint);
        let init = expr(
            2,
            HirExpressionKind::ConversionAssign {
                target: Box::new(expr(3, HirExpressionKind::Path(def), int)),
                source: Box::new(expr(
                    4,
                    HirExpressionKind::Literal(HirLiteral::String(value)),
                    text,
                )),
                recovery: Some(Box::new(expr(
                    5,
                    HirExpressionKind::Literal(HirLiteral::Int(0)),
                    int,
                ))),
                params: vec![hint],
            },
            int,
        );
        statements.push((
            base,
            HirStatement {
                id: HirId(1 + n as u32),
                span,
                kind: HirStatementKind::Local(HirLocal {
                    def_id: def,
                    name,
                    ty: Some(int),
                    init: Some(init),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
            },
        ));
    }
    let hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(
            statements.into_iter().map(|(_, s)| s).collect(),
            None,
            span,
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = PythonCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    for (name, value, base) in [
        ("hx", "ff", 16),
        ("bn", "101", 2),
        ("oc", "77", 8),
        ("bad", "zz", 16),
    ] {
        let expected = format!(
            "l_{name} = _faber_text_int(\"{value}\", {base}, -2147483648, 2147483647, lambda: 0)"
        );
        assert!(code.contains(&expected), "missing {expected}:\n{code}");
        assert!(!code.contains(&format!("l_{name} = l_{name} =")));
    }
    let script = code.replace(
        "l_bad = _faber_text_int(\"zz\", 16, -2147483648, 2147483647, lambda: 0)",
        "l_bad = _faber_text_int(\"zz\", 16, -2147483648, 2147483647, lambda: 0)\n    assert l_hx == 255 and l_bn == 5 and l_oc == 63 and l_bad == 0",
    );
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(script)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
