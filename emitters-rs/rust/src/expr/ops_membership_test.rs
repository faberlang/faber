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

#[test]
fn symmetric_membership_preserves_lhs_then_rhs_order_and_refuses_spaces_and_ledgers() {
    let mut types = TypeTable::new();
    let str_ty = types.intern(Type::Primitive(Primitive::String));
    let ascii_ty = types.intern(Type::Primitive(Primitive::Ascii));
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let list_str_ty = types.intern(Type::Array(str_ty));
    let set_str_ty = types.intern(Type::Set(str_ty));
    let map_str_ty = types.intern(Type::Map(str_ty, i64_ty));
    let ledger_ty = types.intern(Type::Ledger(str_ty, i64_ty));
    let space_ty = types.intern(Type::Space(radix_hir::DefId(99)));
    let step_id = types.intern_index(radix_types::IndexExpr::Literal(1));
    let range_ty = types.intern(Type::Range(i64_ty, step_id));

    let node = |id, ty| HirExpression {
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

    let emit = |op, lhs, rhs, wrap| {
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        emitter.expr_overrides = vec![(HirId(1), "lhs_val".into()), (HirId(2), "rhs_val".into())];
        generate_binary_expr_with_emitter(&mut emitter, op, &lhs, &rhs, None, wrap, None)
            .map(|()| writer.finish())
    };

    // Forward text `∈`/`∉` binds LHS needle strictly before RHS haystack.
    let fwd_text = emit(HirBinOp::Between, node(1, str_ty), node(2, str_ty), false).unwrap();
    let lhs_pos = fwd_text.find("lhs_val").unwrap();
    let rhs_pos = fwd_text.find("rhs_val").unwrap();
    assert!(lhs_pos < rhs_pos, "expected LHS before RHS: {fwd_text}");
    assert_eq!(fwd_text.matches("lhs_val").count(), 1, "{fwd_text}");
    assert_eq!(fwd_text.matches("rhs_val").count(), 1, "{fwd_text}");
    assert!(
        fwd_text.contains("__haystack.contains(__needle.as_str())"),
        "{fwd_text}"
    );

    let fwd_text_neg = emit(
        HirBinOp::NotBetween,
        node(1, ascii_ty),
        node(2, str_ty),
        true,
    )
    .unwrap();
    assert!(fwd_text_neg.starts_with("(!{"), "{fwd_text_neg}");
    assert!(
        fwd_text_neg.find("lhs_val").unwrap() < fwd_text_neg.find("rhs_val").unwrap(),
        "{fwd_text_neg}"
    );

    // Reverse text `∋`/`∌` binds LHS haystack strictly before RHS needle.
    let rev_text = emit(
        HirBinOp::Contains,
        node(1, str_ty),
        node(2, ascii_ty),
        false,
    )
    .unwrap();
    assert!(
        rev_text.find("lhs_val").unwrap() < rev_text.find("rhs_val").unwrap(),
        "{rev_text}"
    );
    assert_eq!(rev_text.matches("lhs_val").count(), 1, "{rev_text}");
    assert_eq!(rev_text.matches("rhs_val").count(), 1, "{rev_text}");
    assert!(rev_text.contains("let __haystack: String = "), "{rev_text}");
    assert!(rev_text.contains("let __needle: String = "), "{rev_text}");

    let rev_text_neg = emit(
        HirBinOp::NotContains,
        node(1, str_ty),
        node(2, str_ty),
        true,
    )
    .unwrap();
    assert!(rev_text_neg.starts_with("(!{"), "{rev_text_neg}");

    // Reverse collections and ranges keep LHS receiver evaluated once before RHS member.
    for (lhs_ty, rhs_ty, needle_fragment) in [
        (
            list_str_ty,
            str_ty,
            "let __haystack = &(lhs_val); let __needle = &(rhs_val);",
        ),
        (set_str_ty, str_ty, "(lhs_val).contains("),
        (map_str_ty, str_ty, "(lhs_val).contains_key("),
        (range_ty, i64_ty, "lhs_val.continet("),
    ] {
        let out = emit(HirBinOp::Contains, node(1, lhs_ty), node(2, rhs_ty), false).unwrap();
        assert!(
            out.contains(needle_fragment),
            "missing {needle_fragment} in {out}"
        );
        assert!(
            out.find("lhs_val").unwrap() < out.find("rhs_val").unwrap(),
            "{out}"
        );
        assert_eq!(out.matches("lhs_val").count(), 1, "{out}");
        assert_eq!(out.matches("rhs_val").count(), 1, "{out}");
    }

    // Spaces and ledgers refuse explicitly in both directions.
    assert!(emit(HirBinOp::Between, node(1, i64_ty), node(2, space_ty), false).is_err());
    assert!(
        emit(
            HirBinOp::Contains,
            node(1, space_ty),
            node(2, i64_ty),
            false
        )
        .is_err()
    );
    assert!(
        emit(
            HirBinOp::Between,
            node(1, str_ty),
            node(2, ledger_ty),
            false
        )
        .is_err()
    );
    assert!(
        emit(
            HirBinOp::Contains,
            node(1, ledger_ty),
            node(2, str_ty),
            false
        )
        .is_err()
    );
}
