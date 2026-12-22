//! Emit tests for the float cells (N7e, N7E-6): a `saturating<W>` cell is the
//! bare float of width `W`; a `trapping<W>` cell is checked only at the
//! implicit store node and at the end of a conversion into it.

use super::*;
use radix_hir::{DefId, HirBlock, HirId, HirLocal, HirModule};
use radix_hir::{HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span};
use radix_types::{FloatPolicy, NumericWidth, TypeId};

fn span() -> Span {
    Span::new(0, 1)
}

fn codegen<'a>(
    types: &'a TypeTable,
    interner: &'a mut Interner,
    bindings: &[(u32, &str, TypeId)],
) -> GoCodegen<'a> {
    let locals = bindings
        .iter()
        .map(|(def, name, ty)| HirStatement {
            id: HirId(*def),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(*def),
                name: interner.intern(name),
                ty: Some(*ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: span(),
        })
        .collect();
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(locals, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    GoCodegen::new(hir, types, interner)
}

fn cell(types: &mut TypeTable, policy: FloatPolicy, width: NumericWidth) -> TypeId {
    types.intern(Type::PolicyFloat(policy, width))
}

fn bare(types: &mut TypeTable, width: NumericWidth) -> TypeId {
    types.intern(Type::SizedNumeric(Primitive::Float, width))
}

fn issue_of(error: &CodegenError) -> &str {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .unwrap_or_default()
}

#[test]
fn policy_float_half_widths_still_fail_closed() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f16_cell = cell(&mut types, FloatPolicy::Trapping, NumericWidth::F16);
    let bf16_cell = cell(&mut types, FloatPolicy::Saturating, NumericWidth::BF16);
    let cg = codegen(&types, &mut interner, &[]);
    for ty in [f16_cell, bf16_cell] {
        let error = types::type_to_go(&cg, ty).expect_err("half-width cell refuses");
        assert_eq!(issue_of(&error), "go_type_unsupported_not_yet");
    }
}

#[test]
fn trapping_float_store_raises_faber_trap() {
    let mut interner = Interner::new();
    let u_sym = interner.intern("u");
    let mut types = TypeTable::new();
    let f32_cell = cell(&mut types, FloatPolicy::Trapping, NumericWidth::F32);
    let f64_ty = bare(&mut types, NumericWidth::F64);
    let cg = codegen(&types, &mut interner, &[(1, "u", f32_cell)]);
    let source = radix_hir::HirExpression {
        id: HirId(2),
        kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Float(1e40)),
        ty: Some(f64_ty),
        span: span(),
    };
    let site = radix_hir::HirStoreSite {
        kind: radix_hir::HirStoreKind::Declaration,
        slot: Some(u_sym),
        inferred_from: None,
        inferred_text: None,
    };
    let mut writer = crate::CodeWriter::new();
    super::exact::generate_float_store(&cg, &source, f32_cell, &site, &mut writer)
        .expect("trapping f32 store emits");
    let code = writer.finish();
    assert!(
        code.contains("panic(rt.TrapFail(m + \" does not fit in `f32` (declaration of `u`)\"))"),
        "expected rt.TrapFail in float store: {code}"
    );
    assert!(
        cg.runtime_refs
            .used()
            .contains(&radix_codegen_shared::runtime_api::Namespace::Trap),
        "trapping float store must note the trap family"
    );
}

#[test]
fn float_classification_methods_emit_for_every_supported_float_receiver() {
    let mut interner = Interner::new();
    let finite_sym = interner.intern("finite");
    let infinite_sym = interner.intern("infinite");
    let nan_sym = interner.intern("nan");
    let mut types = TypeTable::new();
    let bool_ty = types.primitive(Primitive::Bool);
    let float_ty = types.primitive(Primitive::Float);
    let f64_ty = bare(&mut types, NumericWidth::F64);
    let f32_ty = bare(&mut types, NumericWidth::F32);
    let f16_ty = bare(&mut types, NumericWidth::F16);
    let bf16_ty = bare(&mut types, NumericWidth::BF16);
    let trap_f32_ty = cell(&mut types, FloatPolicy::Trapping, NumericWidth::F32);
    let sat_f64_ty = cell(&mut types, FloatPolicy::Saturating, NumericWidth::F64);
    let trap_f16_ty = cell(&mut types, FloatPolicy::Trapping, NumericWidth::F16);
    let ranged_f32_ty = types.intern(Type::RangedFloat {
        policy: FloatPolicy::Trapping,
        width: NumericWidth::F32,
        lo: 0.0_f64.to_bits(),
        hi: 1.0_f64.to_bits(),
        hi_inclusive: true,
    });
    let ranged_f64_ty = types.intern(Type::RangedFloat {
        policy: FloatPolicy::Saturating,
        width: NumericWidth::F64,
        lo: 0.0_f64.to_bits(),
        hi: 1.0_f64.to_bits(),
        hi_inclusive: true,
    });

    let cases: &[(u32, &str, TypeId, bool)] = &[
        (1, "v_float", float_ty, false),
        (2, "v_f64", f64_ty, false),
        (3, "v_f32", f32_ty, true),
        (4, "v_f16", f16_ty, true),
        (5, "v_bf16", bf16_ty, true),
        (6, "v_trap_f32", trap_f32_ty, true),
        (7, "v_sat_f64", sat_f64_ty, false),
        (8, "v_trap_f16", trap_f16_ty, true),
        (9, "v_ranged_f32", ranged_f32_ty, true),
        (10, "v_ranged_f64", ranged_f64_ty, false),
    ];

    let bindings: Vec<(u32, &str, TypeId)> = cases
        .iter()
        .map(|(def, name, ty, _)| (*def, *name, *ty))
        .collect();
    let cg = codegen(&types, &mut interner, &bindings);

    for &(def, name, ty, widens) in cases {
        let receiver = radix_hir::HirExpression {
            id: HirId(100 + def),
            kind: radix_hir::HirExpressionKind::Path(DefId(def)),
            ty: Some(ty),
            span: span(),
        };
        let expected_arg = if widens {
            format!("float64(l_{name})")
        } else {
            format!("l_{name}")
        };
        for (method, expected) in [
            (
                finite_sym,
                format!(
                    "func(v float64) bool {{ return !math.IsNaN(v) && !math.IsInf(v, 0) }}({expected_arg})"
                ),
            ),
            (infinite_sym, format!("math.IsInf({expected_arg}, 0)")),
            (nan_sym, format!("math.IsNaN({expected_arg})")),
        ] {
            let call_expr = radix_hir::HirExpression {
                id: HirId(200 + def),
                kind: radix_hir::HirExpressionKind::MethodCall(
                    Box::new(receiver.clone()),
                    method,
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
                ty: Some(bool_ty),
                span: span(),
            };
            let mut writer = crate::CodeWriter::new();
            let emitted = super::generate_expr(&cg, &call_expr, &mut writer);
            if ty == trap_f16_ty {
                assert_eq!(
                    issue_of(&emitted.unwrap_err()),
                    "go_type_unsupported_not_yet"
                );
                continue;
            }
            emitted.unwrap_or_else(|err| panic!("failed for {name}: {err:?}"));
            let expected = if ty == f16_ty || ty == bf16_ty {
                let (field, infinity) = if ty == f16_ty {
                    ("faberF16", "0x7c00")
                } else {
                    ("faberBF16", "0x7f80")
                };
                let comparison = if method == finite_sym {
                    "<"
                } else if method == infinite_sym {
                    "=="
                } else {
                    ">"
                };
                format!("((l_{name}).{field} & 0x7fff {comparison} {infinity})")
            } else {
                expected
            };
            assert_eq!(writer.finish(), expected, "unexpected Go code for {name}");
        }
    }

    // Verify Go import walker records `math` for ranged float classification too.
    let ranged_call = radix_hir::HirExpression {
        id: HirId(300),
        kind: radix_hir::HirExpressionKind::MethodCall(
            Box::new(radix_hir::HirExpression {
                id: HirId(301),
                kind: radix_hir::HirExpressionKind::Path(DefId(9)),
                ty: Some(ranged_f32_ty),
                span: span(),
            }),
            finite_sym,
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(bool_ty),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(302),
                kind: HirStatementKind::Expr(ranged_call),
                span: span(),
            }],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let cg_needs = GoCodegen::new(&hir, &types, &interner);
    let needs = crate::go_needs::collect_go_needs(&cg_needs, &hir);
    assert!(
        needs.imports().contains("math"),
        "expected math import for ranged float classification, got {:?}",
        needs.imports()
    );
}
