//! F9 ruling 28 and #4688: numeric superscript integer powers (`x⁰`, `x¹`, `x²`,
//! `x¹⁰`, `x⁻¹`) resolve through the same `power` intrinsic as explicit
//! `.power(n)` calls, preserving every numeric receiver's exponent rules, result
//! type, rounding, overflow, and failure behavior.

use crate::PassConfig;
use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::{
    AnalyzedFixture, analyze_source_la, analyze_source_with_config, assert_rejects_with_id_la,
};
use radix_diagnostics::DiagnosticId;
use radix_hir::{
    HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind, HirItemKind, HirLiteral,
    HirStatementKind,
};
use radix_types::Type;

#[test]
fn constant_negative_exponent_on_an_integer_receiver_is_a_compile_error() {
    for source in [
        "incipit {\nnota 2.power(-1)\n}\n",
        "incipit {\nsit signatus two ← 2\nnota two.power(-1)\n}\n",
        "incipit {\nsit u8 two ← 2\nnota two.power(-3)\n}\n",
        "incipit {\nsit i16 two ← 2\nnota two.power(1 - 2)\n}\n",
        "incipit {\nnota 2⁻¹\n}\n",
        "incipit {\nsit signatus two ← 2\nnota two⁻¹\n}\n",
        "incipit {\nsit u8 two ← 2\nnota two⁻³\n}\n",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::PowerExponentNegative);
    }
}

fn error_ids(fixture: &AnalyzedFixture) -> Vec<Option<DiagnosticId>> {
    fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect()
}

fn first_return_expr(fixture: &AnalyzedFixture) -> (&HirExpression, Type) {
    let hir = fixture.hir.as_ref().expect("hir");
    let fun = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .expect("function");
    let body = fun.body.as_ref().expect("body");
    let expr = body
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Return(Some(expr)) => Some(expr),
            _ => None,
        })
        .or(body.expr.as_deref())
        .expect("return expr");
    let ty = expr.ty.expect("return expr type");
    (expr, fixture.types.get(ty).clone())
}

fn expr_shape(expr: &HirExpression, fixture: &AnalyzedFixture) -> String {
    let ty = expr
        .ty
        .map(|id| format!("{:?}", fixture.types.get(id)))
        .unwrap_or_else(|| "None".to_owned());
    let body = match &expr.kind {
        HirExpressionKind::Literal(lit) => match lit {
            HirLiteral::Int(v) => format!("Int({v})"),
            HirLiteral::BigInt(s) => format!("BigInt({s})"),
            HirLiteral::Float(v) => format!("Float({v:?})"),
            HirLiteral::FloatText { text, value, atom } => format!(
                "FloatText({:?}, {value:?}, {atom:?})",
                fixture.interner.resolve(*text)
            ),
            HirLiteral::IntText { text, value } => {
                format!("IntText({:?}, {value})", fixture.interner.resolve(*text))
            }
            other => format!("{other:?}"),
        },
        HirExpressionKind::Path(def) => format!("Path({def:?})"),
        HirExpressionKind::Unary(op, inner) => {
            format!("Unary({op:?}, {})", expr_shape(inner, fixture))
        }
        HirExpressionKind::Binary(op, lhs, rhs) => format!(
            "Binary({op:?}, {}, {})",
            expr_shape(lhs, fixture),
            expr_shape(rhs, fixture)
        ),
        HirExpressionKind::MethodCall(recv, name, type_args, args, conv) => {
            let name = fixture.interner.resolve(*name);
            let name = if name == "__faber_glyph_power" {
                "power"
            } else {
                name
            };
            let args: Vec<String> = args
                .iter()
                .map(|HirCallArg { expr, .. }| expr_shape(expr, fixture))
                .collect();
            let targs: Vec<String> = type_args
                .iter()
                .map(|id| format!("{:?}", fixture.types.get(*id)))
                .collect();
            format!(
                "MethodCall({}, {name:?}, [{targs}], [{args}], conv={})",
                expr_shape(recv, fixture),
                conv.is_some(),
                targs = targs.join(", "),
                args = args.join(", ")
            )
        }
        HirExpressionKind::Conversion {
            source: inner,
            target,
            params,
            recovery,
            route,
            implicit,
        } => {
            let target_desc = match target {
                HirConversionTarget::Type(id) => format!("{:?}", fixture.types.get(*id)),
                other => format!("{other:?}"),
            };
            let params: Vec<&str> = params
                .iter()
                .map(|p| fixture.interner.resolve(*p))
                .collect();
            format!(
                "Conversion({}, {target_desc}, params={params:?}, recovery={}, route={route:?}, implicit={})",
                expr_shape(inner, fixture),
                recovery.is_some(),
                implicit.is_some()
            )
        }
        other => format!("{other:?}"),
    };
    format!("{body} : {ty}")
}

fn assert_equivalent_la(
    label: &str,
    sup_src: &str,
    method_src: &str,
) -> Result<Type, Vec<Option<DiagnosticId>>> {
    let sup = analyze_source_la(sup_src);
    let method = analyze_source_la(method_src);
    let sup_errs = error_ids(&sup);
    let method_errs = error_ids(&method);
    assert_eq!(
        sup_errs, method_errs,
        "{label}: error mismatch\nsup source: {sup_src}\nsup diags: {:?}\nmethod source: {method_src}\nmethod diags: {:?}",
        sup.diagnostics, method.diagnostics
    );
    if !sup_errs.is_empty() {
        return Err(sup_errs);
    }
    let (sup_expr, sup_ty) = first_return_expr(&sup);
    let (method_expr, method_ty) = first_return_expr(&method);
    assert_eq!(
        sup_ty, method_ty,
        "{label}: return type mismatch\nsup: {sup_src}\nmethod: {method_src}"
    );
    let sup_shape = expr_shape(sup_expr, &sup);
    let method_shape = expr_shape(method_expr, &method);
    assert_eq!(
        sup_shape, method_shape,
        "{label}: HIR shape mismatch\nsup: {sup_shape}\nmethod: {method_shape}"
    );
    Ok(sup_ty)
}

#[test]
fn numeric_superscript_matrix_matches_power_method_for_nonconstant_bases() {
    let exps = [
        ("⁰", "0"),
        ("¹", "1"),
        ("²", "2"),
        ("¹⁰", "10"),
        ("⁻¹", "-1"),
    ];

    // Integer, modular, saturating, unbounded, decimal, and floating-point families:
    // Every superscript form must match its explicit `.power(n)` counterpart in outcome,
    // diagnostics, result type, and lowered HIR shape.
    //
    // Note existing numeric contracts preserved verbatim across both spellings:
    // - `modulus<u8>`, `modulus<u64>`, and `saturatus<u8>` coerce `-1` through the `Inner`
    //   exponent slot via an implicit `Conversion` node before
    //   `reject_negative_potentia_exponent` sees it, returning `Ok(...)` because
    //   `const_int_exact` returns `None` on `Conversion`.
    // - `modulus<i8>`, `saturatus<i8>`, signed/unsigned fixed-width integers, and `inf`
    //   reject constant negative exponents with `PowerExponentNegative`.
    // - Bare `decimalis` (`Primitive::Decimal`) is omitted from `TypeChecker::is_numeric`,
    //   so negating the literal exponent emits `SemanticNumericOperandRequired011` for
    //   both `x⁻¹` and `x.power(-1)`.
    // - `d64`, `decimalis[2]`, and `decimalis[32, 2]` coerce `-1` to `FloatText("1")`
    //   wrapped in an implicit `Conversion`, so `const_int_exact` returns `None` and both
    //   spellings pass typecheck (runtime negative-exponent trap/error).
    // - Floating-point families (`fractus`, `f64`, `f32`, `f16`, `bf16`) admit `-1`.
    let families: [(&str, Option<DiagnosticId>); 25] = [
        ("signatus", Some(DiagnosticId::PowerExponentNegative)),
        ("i8", Some(DiagnosticId::PowerExponentNegative)),
        ("i16", Some(DiagnosticId::PowerExponentNegative)),
        ("i32", Some(DiagnosticId::PowerExponentNegative)),
        ("i64", Some(DiagnosticId::PowerExponentNegative)),
        ("i128", Some(DiagnosticId::PowerExponentNegative)),
        ("u8", Some(DiagnosticId::PowerExponentNegative)),
        ("u16", Some(DiagnosticId::PowerExponentNegative)),
        ("u32", Some(DiagnosticId::PowerExponentNegative)),
        ("u64", Some(DiagnosticId::PowerExponentNegative)),
        ("u128", Some(DiagnosticId::PowerExponentNegative)),
        ("inf", Some(DiagnosticId::PowerExponentNegative)),
        ("modulus<u8>", None),
        ("modulus<i8>", Some(DiagnosticId::PowerExponentNegative)),
        ("modulus<u64>", None),
        ("saturatus<u8>", None),
        ("saturatus<i8>", Some(DiagnosticId::PowerExponentNegative)),
        ("d64", None),
        (
            "decimalis",
            Some(DiagnosticId::SemanticNumericOperandRequired011),
        ),
        ("decimalis[2]", None),
        ("decimalis[32, 2]", None),
        ("fractus", None),
        ("f64", None),
        ("f32", None),
        ("f16", None),
    ];

    for (ty, neg_diag) in families {
        for (sup, arg) in exps {
            let label = format!("{ty}^{arg}");
            let sup_src = format!("functio f({ty} x) → {ty} ⇥ textus {{ redde x{sup} }}");
            let method_src =
                format!("functio f({ty} x) → {ty} ⇥ textus {{ redde x.power({arg}) }}");
            let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
            if arg == "-1"
                && let Some(expected_diag) = neg_diag
            {
                assert!(
                    outcome
                        .as_ref()
                        .is_err_and(|errs| errs.contains(&Some(expected_diag))),
                    "{label}: expected {expected_diag:?}, got {outcome:?}"
                );
            } else {
                assert!(outcome.is_ok(), "{label}: expected Ok, got {outcome:?}");
            }
        }
    }

    // Also verify bf16 (all exponents including -1).
    for (sup, arg) in exps {
        let label = format!("bf16^{arg}");
        let sup_src = format!("functio f(bf16 x) → bf16 ⇥ textus {{ redde x{sup} }}");
        let method_src = format!("functio f(bf16 x) → bf16 ⇥ textus {{ redde x.power({arg}) }}");
        assert!(
            assert_equivalent_la(&label, &sup_src, &method_src).is_ok(),
            "{label}"
        );
    }

    // Pin exact HIR coercion/folding shapes on negative exponents for key families.
    for (src, needle) in [
        (
            "functio f(modulus<u8> x) → modulus<u8> ⇥ textus { redde x⁻¹ }",
            "Conversion(Unary(Neg, Int(1) : Primitive(Int)) : Primitive(Int), ModularWord(U8)",
        ),
        (
            "functio f(saturatus<u8> x) → saturatus<u8> ⇥ textus { redde x⁻¹ }",
            "Conversion(Unary(Neg, Int(1) : Primitive(Int)) : Primitive(Int), SaturatingWord(U8)",
        ),
        (
            "functio f(d64 x) → d64 ⇥ textus { redde x⁻¹ }",
            "Conversion(Unary(Neg, FloatText(\"1\", 1.0, None) : SizedNumeric(Int, D64))",
        ),
        (
            "functio f(fractus x) → fractus ⇥ textus { redde x⁻¹ }",
            "Unary(Neg, FloatText(\"1\", 1.0, None) : Primitive(Float))",
        ),
        (
            "functio f(f32 x) → f32 ⇥ textus { redde x⁻¹ }",
            "Unary(Neg, Float(1.0) : SizedNumeric(Float, F32))",
        ),
    ] {
        let res = analyze_source_la(src);
        assert!(error_ids(&res).is_empty(), "{src}: {:?}", res.diagnostics);
        let shape = expr_shape(first_return_expr(&res).0, &res);
        assert!(
            shape.contains(needle),
            "{src}: expected shape containing {needle}, got {shape}"
        );
    }
}

#[test]
fn numeric_superscript_matrix_matches_power_method_for_constant_bases() {
    let exps = [
        ("⁰", "0"),
        ("¹", "1"),
        ("²", "2"),
        ("¹⁰", "10"),
        ("⁻¹", "-1"),
    ];

    // Integer constant bases: negative exponent rejects with PowerExponentNegative.
    for (base, ret_ty) in [("2", "signatus"), ("0", "signatus"), ("(-2)", "signatus")] {
        for (sup, arg) in exps {
            let label = format!("{base}^{arg} -> {ret_ty}");
            let sup_src = format!("functio f() → {ret_ty} ⇥ textus {{ redde {base}{sup} }}");
            let method_src =
                format!("functio f() → {ret_ty} ⇥ textus {{ redde {base}.power({arg}) }}");
            let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
            if arg == "-1" {
                assert!(
                    outcome.as_ref().is_err_and(
                        |errs| errs.contains(&Some(DiagnosticId::PowerExponentNegative))
                    ),
                    "{label}: got {outcome:?}"
                );
            } else {
                assert!(outcome.is_ok(), "{label}: got {outcome:?}");
            }
        }
    }

    // Float constant bases: including contextual f32 narrowing and -1.
    for (base, ret_ty) in [
        ("2.0", "fractus"),
        ("0.0", "fractus"),
        ("(-2.0)", "fractus"),
        ("2.0", "f32"),
        ("0.1", "f32"),
        ("2.0", "f16"),
    ] {
        for (sup, arg) in exps {
            let label = format!("{base}^{arg} -> {ret_ty}");
            let sup_src = format!("functio f() → {ret_ty} ⇥ textus {{ redde {base}{sup} }}");
            let method_src =
                format!("functio f() → {ret_ty} ⇥ textus {{ redde {base}.power({arg}) }}");
            let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
            assert!(outcome.is_ok(), "{label}: got {outcome:?}");
        }
    }

    // Decimal constant base in decimal slots:
    // - Decimal values bound via a decimal slot (`sit d64 b ← 1.5`) follow the existing
    //   d64/decimal[32, 2] rule (admitting 0/1/2/10 and rejecting -1 with PowerExponentNegative).
    // - Bare `1.5` does not receive decimal slot expectation (`float_literal_receiver_expected`
    //   skips decimal widths), so both `1.5⁰` and `1.5.power(0)` synthesize `f64` and mismatch identically.
    for (init, ret_ty) in [
        ("1.5", "d64"),
        ("0.00000001", "d64"),
        ("1.5", "decimalis[32, 2]"),
    ] {
        for (sup, arg) in exps {
            let label = format!("{ret_ty}({init})^{arg}");
            let sup_src = format!(
                "functio f() → {ret_ty} ⇥ textus {{\nsit {ret_ty} b ← {init}\nredde b{sup}\n}}"
            );
            let method_src = format!(
                "functio f() → {ret_ty} ⇥ textus {{\nsit {ret_ty} b ← {init}\nredde b.power({arg})\n}}"
            );
            let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
            assert!(outcome.is_ok(), "{label}: got {outcome:?}");
        }
    }
    for (sup, arg) in exps {
        let label = format!("bare decimal-looking 1.5^{arg} -> d64");
        let sup_src = format!("functio f() → d64 ⇥ textus {{ redde 1.5{sup} }}");
        let method_src = format!("functio f() → d64 ⇥ textus {{ redde 1.5.power({arg}) }}");
        let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
        assert!(
            outcome
                .as_ref()
                .is_err_and(|errs| errs.contains(&Some(DiagnosticId::ExpressionTypeMismatch))),
            "{label}: expected ExpressionTypeMismatch, got {outcome:?}"
        );
    }
}

#[test]
fn rational_superscript_matrix_matches_power_method_including_negative_exponents() {
    let exps = [
        ("⁰", "0"),
        ("¹", "1"),
        ("²", "2"),
        ("¹⁰", "10"),
        ("⁻¹", "-1"),
    ];

    for (sup, arg) in exps {
        // Nonconstant rational base (infallible: no `⇥ textus` required).
        let label = format!("rationalis x^{arg}");
        let sup_src = format!("functio f(rationalis x) → rationalis {{ redde x{sup} }}");
        let method_src = format!("functio f(rationalis x) → rationalis {{ redde x.power({arg}) }}");
        let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
        assert!(outcome.is_ok(), "{label}: got {outcome:?}");

        // Constant rational base.
        let label_const = format!("rationalis (3/2)^{arg}");
        let sup_const = format!(
            "functio f() → rationalis {{ redde (rationalis {{ numerator ← 3, denominator ← 2 }}){sup} }}"
        );
        let method_const = format!(
            "functio f() → rationalis {{ redde (rationalis {{ numerator ← 3, denominator ← 2 }}).power({arg}) }}"
        );
        let outcome_const = assert_equivalent_la(&label_const, &sup_const, &method_const);
        assert!(
            outcome_const.is_ok(),
            "{label_const}: got {outcome_const:?}"
        );
    }
}

#[test]
fn superscript_preserves_handler_overflow_and_decimal_rounding_controls() {
    // Under ruling #4896, direct numeric superscripts expose no alternate failure channel
    // (no handler required), while explicit `.power(n)` still requires a handler (`E1137`).
    for (ty, sup, arg) in [
        ("signatus", "²", "2"),
        ("u8", "²", "2"),
        ("inf", "²", "2"),
        ("modulus<u8>", "²", "2"),
        ("saturatus<u8>", "²", "2"),
        ("d64", "²", "2"),
        ("fractus", "²", "2"),
        ("f32", "⁻¹", "-1"),
    ] {
        let label = format!("handler split {ty}^{arg}");
        let sup_src = format!("functio f({ty} x) → {ty} {{ redde x{sup} }}");
        let method_src = format!("functio f({ty} x) → {ty} {{ redde x.power({arg}) }}");
        let sup_res = analyze_source_la(&sup_src);
        let method_res = analyze_source_la(&method_src);
        assert!(
            error_ids(&sup_res).is_empty(),
            "{label}: direct superscript should need no handler, got {:?}",
            sup_res.diagnostics
        );
        assert_eq!(
            error_ids(&method_res),
            vec![Some(DiagnosticId::FailableCallRequiresHandler)],
            "{label}: explicit .power({arg}) should still require a handler"
        );
    }

    // Placing an infallible direct numeric superscript inside `⊥` is rejected (`E1115`).
    let default_on_sup = analyze_source_la("functio f(signatus x) → vacuum { sit _ y ← x² ⊥ 0 }");
    assert_eq!(
        error_ids(&default_on_sup),
        vec![Some(DiagnosticId::CallDefaultOnInfallibleCall)],
        "x² ⊥ 0 must emit CallDefaultOnInfallibleCall"
    );

    // Integer overflow and narrow-width store checking match between superscript and .power(n).
    for (label, sup_src, method_src) in [
        (
            "u8_sq_store_u8",
            "functio f(u8 x) → u8 ⇥ textus { redde x² }",
            "functio f(u8 x) → u8 ⇥ textus { redde x.power(2) }",
        ),
        (
            "u8_pow10_store_u8",
            "functio f(u8 x) → u8 ⇥ textus { redde x¹⁰ }",
            "functio f(u8 x) → u8 ⇥ textus { redde x.power(10) }",
        ),
        (
            "i8_sq_store_i8",
            "functio f(i8 x) → i8 ⇥ textus { redde x² }",
            "functio f(i8 x) → i8 ⇥ textus { redde x.power(2) }",
        ),
        (
            "const_2_pow10_store_u8",
            "functio f() → u8 ⇥ textus { redde 2¹⁰ }",
            "functio f() → u8 ⇥ textus { redde 2.power(10) }",
        ),
        (
            "const_2_pow10_store_i16",
            "functio f() → i16 ⇥ textus { redde 2¹⁰ }",
            "functio f() → i16 ⇥ textus { redde 2.power(10) }",
        ),
        (
            "float_fold_base_pow2",
            "functio f() → fractus ⇥ textus { redde (0.1 + 0.2)² }",
            "functio f() → fractus ⇥ textus { redde (0.1 + 0.2).power(2) }",
        ),
        (
            "chained_f32_pow2_pow3",
            "functio f() → f32 ⇥ textus { redde (2.0²)³ }",
            "functio f() → f32 ⇥ textus { redde 2.0.power(2).power(3) }",
        ),
        (
            "decimal_power_to_i64_via_half_even",
            "functio f(d64 d) → i64 ⇥ textus { redde d² ↦ i64 via half_even }",
            "functio f(d64 d) → i64 ⇥ textus { redde d.power(2) ↦ i64 via half_even }",
        ),
        (
            "decimal_power_to_u8_via_half_even",
            "functio f(d64 d) → u8 ⇥ textus { redde d¹⁰ ↦ u8 via half_even }",
            "functio f(d64 d) → u8 ⇥ textus { redde d.power(10) ↦ u8 via half_even }",
        ),
    ] {
        let _ = assert_equivalent_la(label, sup_src, method_src);
    }

    // English surface check for `size`, `wrapping`, `saturating`, `decimal`, `rational`.
    let en_pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack");
    for (ty, sup, arg, expected_err) in [
        ("signed", "²", "2", None),
        (
            "signed",
            "⁻¹",
            "-1",
            Some(DiagnosticId::PowerExponentNegative),
        ),
        ("float", "⁻¹", "-1", None),
        ("decimal", "²", "2", None),
        (
            "decimal",
            "⁻¹",
            "-1",
            Some(DiagnosticId::SemanticNumericOperandRequired011),
        ),
        ("rational", "⁻¹", "-1", None),
        ("saturating<f32>", "⁻¹", "-1", None),
        ("saturating<f32>", "²", "2", None),
        ("trapping<f32>", "⁻¹", "-1", None),
        ("wrapping<u8>", "¹⁰", "10", None),
        ("wrapping<u8>", "⁻¹", "-1", None),
        ("saturating<u8>", "¹⁰", "10", None),
        ("saturating<u8>", "⁻¹", "-1", None),
    ] {
        let handler = if ty == "rational" { "" } else { " ⇥ string" };
        let sup_src = format!("fn f({ty} x) → {ty}{handler} {{ return x{sup} }}");
        let method_src = format!("fn f({ty} x) → {ty}{handler} {{ return x.power({arg}) }}");
        let mut sup_cfg = PassConfig::base();
        sup_cfg.locale_pack = Some(en_pack.clone());
        let mut method_cfg = PassConfig::base();
        method_cfg.locale_pack = Some(en_pack.clone());
        let sup_res = analyze_source_with_config(&sup_src, sup_cfg);
        let method_res = analyze_source_with_config(&method_src, method_cfg);
        let sup_errs = error_ids(&sup_res);
        assert_eq!(sup_errs, error_ids(&method_res), "en {ty}^{arg}");
        if let Some(diag) = expected_err {
            assert!(
                sup_errs.contains(&Some(diag)),
                "en {ty}^{arg}: expected {diag:?}, got {sup_errs:?}"
            );
        } else {
            assert!(sup_errs.is_empty(), "en {ty}^{arg}: got {sup_errs:?}");
        }
    }

    // Dynamic negative exponent on d64 is accepted at typecheck (runtime trap/error).
    let d64_dyn = analyze_source_la("functio f(d64 d, d64 n) → d64 ⇥ textus { redde d.power(n) }");
    assert!(
        error_ids(&d64_dyn).is_empty(),
        "dynamic d64.power(n) should typecheck: {:?}",
        d64_dyn.diagnostics
    );

    // Note: bare `insignatus` / `unsigned` is not in `IntrinsicReceiver::Numeric`,
    // so both forms fail identically with UnknownMethod.
    for (sup, arg) in [("⁰", "0"), ("²", "2"), ("⁻¹", "-1")] {
        let label = format!("insignatus^{arg}");
        let sup_src = format!("functio f(insignatus x) → insignatus ⇥ textus {{ redde x{sup} }}");
        let method_src =
            format!("functio f(insignatus x) → insignatus ⇥ textus {{ redde x.power({arg}) }}");
        let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
        assert!(
            outcome
                .as_ref()
                .is_err_and(|errs| errs.contains(&Some(DiagnosticId::UnknownMethod))),
            "{label}: got {outcome:?}"
        );
    }
}

#[test]
fn non_numeric_and_complex_receivers_reject_both_forms_identically() {
    for (ty, sup, arg) in [
        ("complexus<f64>", "²", "2"),
        ("textus", "²", "2"),
        ("bivalens", "²", "2"),
    ] {
        let label = format!("{ty}^{arg}");
        let sup_src = format!("functio f({ty} x) → {ty} {{ redde x{sup} }}");
        let method_src = format!("functio f({ty} x) → {ty} {{ redde x.power({arg}) }}");
        let outcome = assert_equivalent_la(&label, &sup_src, &method_src);
        assert!(
            outcome
                .as_ref()
                .is_err_and(|errs| errs.contains(&Some(DiagnosticId::UnknownMethod))),
            "{label}: got {outcome:?}"
        );
    }
}
