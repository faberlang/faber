use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};

fn assert_balanced_parens(code: &str) {
    let mut depth = 0isize;
    for ch in code.chars() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                assert!(depth >= 0, "unmatched ')' in emitted code: {code}");
            }
            _ => {}
        }
    }
    assert_eq!(depth, 0, "unbalanced parens in emitted code: {code}");
}

fn empty_hir() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit_coalesce_direct(
    types: &TypeTable,
    lhs: &HirExpression,
    rhs: &HirExpression,
    overrides: Vec<(HirId, String)>,
) -> String {
    let hir = empty_hir();
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, types);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    emitter.expr_overrides = overrides;
    generate_coalesce_expr_with_emitter(&mut emitter, lhs, rhs).unwrap();
    writer.finish()
}

fn emit_coalesce_as_value(
    types: &TypeTable,
    coalesce: &HirExpression,
    overrides: Vec<(HirId, String)>,
) -> String {
    let hir = empty_hir();
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, types);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    emitter.expr_overrides = overrides;
    generate_expr_as_value_with_emitter(&mut emitter, coalesce).unwrap();
    writer.finish()
}

fn rustc_compile_and_run(harness: &str) {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("main.rs");
    let binary = dir.path().join("probe");
    std::fs::write(&input, harness).unwrap();
    let compile = std::process::Command::new("rustc")
        .args(["--edition=2024", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = std::process::Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn option_value_coalesce_none_emits_balanced_rust_and_runs() {
    let mut types = TypeTable::new();
    let value_ty = types.intern(Type::Primitive(Primitive::Value));
    let opt_value_ty = types.intern(Type::Option(value_ty));
    let none_ty = types.intern(Type::Primitive(Primitive::None));
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let opt_int_ty = types.intern(Type::Option(int_ty));

    let path = |id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(radix_hir::DefId(id)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let lhs = path(1, opt_value_ty);
    let rhs_nil = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        ty: Some(none_ty),
        span: Span::new(0, 0),
    };
    let coalesce = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(
            HirBinOp::Coalesce,
            Box::new(lhs.clone()),
            Box::new(rhs_nil.clone()),
        ),
        ty: Some(value_ty),
        span: Span::new(0, 0),
    };

    let direct = emit_coalesce_direct(&types, &lhs, &rhs_nil, vec![(HirId(1), "l_raw".into())]);
    assert_eq!(direct, "(l_raw).clone().unwrap_or(faber::Valor::Nihil)");
    assert_balanced_parens(&direct);
    assert!(!direct.contains("unwrap_or(faber::Valor::Nihil))"));

    let boxed = emit_coalesce_as_value(&types, &coalesce, vec![(HirId(1), "l_raw".into())]);
    assert_eq!(
        boxed,
        "faber::Valor::from((l_raw).clone().unwrap_or(faber::Valor::Nihil))"
    );
    assert_balanced_parens(&boxed);
    assert!(!boxed.contains("unwrap_or(faber::Valor::Nihil)))"));

    let rhs_opt = path(4, opt_value_ty);
    let opt_or = emit_coalesce_direct(
        &types,
        &lhs,
        &rhs_opt,
        vec![(HirId(1), "l_raw".into()), (HirId(4), "l_alt".into())],
    );
    assert_eq!(opt_or, "(l_raw).clone().or(l_alt.clone())");
    assert_balanced_parens(&opt_or);

    let lhs_int = path(5, opt_int_ty);
    let rhs_int = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(int_ty),
        span: Span::new(0, 0),
    };
    let int_coalesce =
        emit_coalesce_direct(&types, &lhs_int, &rhs_int, vec![(HirId(5), "l_num".into())]);
    assert_eq!(int_coalesce, "(l_num).clone().unwrap_or(0)");
    assert_balanced_parens(&int_coalesce);

    let harness = format!(
        r#"
        extern crate self as faber;
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub enum Valor {{
            Numerus(i64),
            Nihil,
        }}
        fn direct_fn(l_raw: Option<Valor>) -> Valor {{
            {direct}
        }}
        fn boxed_fn(l_raw: Option<Valor>) -> Valor {{
            {boxed}
        }}
        fn or_fn(l_raw: Option<Valor>, l_alt: Option<Valor>) -> Option<Valor> {{
            {opt_or}
        }}
        fn int_fn(l_num: Option<i64>) -> i64 {{
            {int_coalesce}
        }}
        fn main() {{
            assert_eq!(direct_fn(None), Valor::Nihil);
            assert_eq!(direct_fn(Some(Valor::Numerus(42))), Valor::Numerus(42));
            assert_eq!(boxed_fn(None), Valor::Nihil);
            assert_eq!(boxed_fn(Some(Valor::Numerus(7))), Valor::Numerus(7));
            assert_eq!(or_fn(None, Some(Valor::Numerus(9))), Some(Valor::Numerus(9)));
            assert_eq!(or_fn(Some(Valor::Numerus(1)), None), Some(Valor::Numerus(1)));
            assert_eq!(int_fn(None), 0);
            assert_eq!(int_fn(Some(5)), 5);
        }}
        "#
    );
    rustc_compile_and_run(&harness);
}
