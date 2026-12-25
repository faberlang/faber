use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule, HirRangeKind};
use radix_lexer::{Interner, Span};
use radix_types::NumericWidth;

#[test]
fn membership_carriers_typecheck() {
    let mut types = TypeTable::new();
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let i128_ty = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    ));
    let step_id = types.intern_index(radix_types::IndexExpr::Literal(1));
    let range_ty = types.intern(Type::Range(i128_ty, step_id));
    let range_i64_ty = types.intern(Type::Range(i64_ty, step_id));
    let expr = |id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(radix_hir::DefId(id)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut emitted = Vec::new();
    for (stored, stepped, wider, op) in [
        (false, false, false, HirBinOp::InRange),
        (false, true, false, HirBinOp::NotInRange),
        (true, false, false, HirBinOp::InRange),
        (false, true, true, HirBinOp::InRange),
    ] {
        let bound = if wider { i64_ty } else { i128_ty };
        let lhs = expr(1, if wider { i128_ty } else { i64_ty });
        let rhs = if stored {
            expr(5, range_ty)
        } else {
            HirExpression {
                id: HirId(5),
                ty: Some(range_ty),
                span: Span::new(0, 0),
                kind: HirExpressionKind::Range {
                    start: Box::new(expr(2, bound)),
                    end: Box::new(expr(3, bound)),
                    step: stepped.then(|| Box::new(expr(4, bound))),
                    step_fact: radix_hir::HirRangeStepFact::Unknown,
                    kind: HirRangeKind::Inclusive,
                    descending: false,
                    implied_start: false,
                },
            }
        };
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        emitter.expr_overrides = vec![
            (HirId(1), if wider { "wide" } else { "value" }.into()),
            (HirId(2), if wider { "low64" } else { "low" }.into()),
            (
                HirId(3),
                if wider {
                    "high64"
                } else {
                    "(i128::from(count) - 1)"
                }
                .into(),
            ),
            (HirId(4), if wider { "stride64" } else { "stride" }.into()),
            (HirId(5), "stored".into()),
        ];
        generate_binary_expr_with_emitter(&mut emitter, op, &lhs, &rhs, None, false, None).unwrap();
        let text = writer.finish();
        assert!(!text.contains("as i64"), "{text}");
        assert!(text.contains("as i128"), "{text}");
        emitted.push(text);
    }
    // Bare literal bound above i32::MAX must type-check both on the same-carrier path
    // and on the joined-carrier inline path without defaulting to i32.
    let large_lit_range = HirExpression {
        id: HirId(10),
        ty: Some(range_i64_ty),
        span: Span::new(0, 0),
        kind: HirExpressionKind::Range {
            start: Box::new(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: Some(i64_ty),
                span: Span::new(0, 0),
            }),
            end: Box::new(HirExpression {
                id: HirId(12),
                kind: HirExpressionKind::Literal(HirLiteral::Int(10_000_000_000)),
                ty: Some(i64_ty),
                span: Span::new(0, 0),
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: HirRangeKind::Inclusive,
            descending: false,
            implied_start: false,
        },
    };
    for (lhs_ty, lhs_name, expect_ascribed) in [(i64_ty, "value", false), (i128_ty, "wide", true)] {
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        emitter.expr_overrides = vec![(HirId(1), lhs_name.into())];
        generate_binary_expr_with_emitter(
            &mut emitter,
            HirBinOp::InRange,
            &expr(1, lhs_ty),
            &large_lit_range,
            None,
            false,
            None,
        )
        .unwrap();
        let large_lit_text = writer.finish();
        assert!(large_lit_text.contains("10000000000"), "{large_lit_text}");
        if expect_ascribed {
            assert!(
                large_lit_text.contains("let __range_end: i128"),
                "{large_lit_text}"
            );
        } else {
            assert!(
                !large_lit_text.contains("let __range_end"),
                "{large_lit_text}"
            );
        }
        emitted.push(large_lit_text);
    }
    let harness = format!(
        r#"
extern crate self as faber;
pub struct Intervallum<T>(T,T);
impl<T> Intervallum<T> {{ pub fn inclusive(a:T,b:T)->Self {{ Self(a,b) }} pub fn inclusive_per(a:T,b:T,_:T)->Self {{ Self(a,b) }} pub fn continet(&self,_:&T)->bool {{ true }} }}
pub enum Trap {{ RangeStep }}
pub mod trap {{ pub fn require(_:bool,_:super::Trap) {{}} }}
fn probe(value:i64,wide:i128,low:i128,count:i64,stride:i128,low64:i64,high64:i64,stride64:i64,stored:Intervallum<i128>) {{ let _ = ({}); }}
fn fixtures() {{
    for (value, low, count) in [(0, 0, 0), (0, 0, 1), (i64::MIN, i128::from(i64::MIN), i64::MAX), (i64::MAX, 5, 1)] {{
        probe(value, i128::from(value), low, count, 1, 0, 1, 1, Intervallum(low, i128::from(count) - 1));
    }}
}}
"#,
        emitted.join(",")
    );
    let dir = std::env::temp_dir().join(format!("faber-membership-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("probe.rs");
    std::fs::write(&input, harness).unwrap();
    let output = std::process::Command::new("rustc")
        .args(["--crate-type", "lib", "--emit", "metadata", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(dir.join("probe.rmeta"))
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(dir);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
