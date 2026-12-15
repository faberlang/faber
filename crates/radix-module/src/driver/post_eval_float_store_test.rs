#![cfg(feature = "mir-clif")]

use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_diagnostics::DiagnosticId;

#[test]
fn post_eval_float_store() {
    let session = Session::new(Config::default().with_dev_locale_root());
    for source in [
        "const f32 X = comptime { let f32 x ← 16777216.0 return x }\nmain { let trapping<f32, 0.0 … 0.0> bad ← X + 1.0 - X }",
        "const f64 BAD = comptime { let f64 x ← 2.0 if x ≻ 1.0 { return x } return 0.0 }\nmain { let trapping<f64, 0.0 … 1.0> bad ← BAD }",
        "fn result() → f64 { return 2.0 }\nconst f64 BAD = comptime { return result() }\nmain { const saturating<f64, 0.0 … 1.0> bad = BAD }",
        "const trapping<f32> X = comptime { let f32 x ← 16777217.0 return x }\nmain { let trapping<f32, 1.0 … 1.0> bad ← X - 16777216.0 }",
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nmain { let list<trapping<f64, 0.0 … 1.0>> xs ← [BAD] }",
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nmain { let trapping<f64, 0.0 … 1.0> bad ← BAD + 0.0 }",
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nmain { let trapping<f64, 0.0 … 1.0> bad ← BAD * 2.0 }",
        "const f64 BAD = comptime { let f64 x ← -7.5 return x }\nmain { let trapping<f64, 0.0 … 0.25> bad ← BAD % 2.0 }",
        "const f64 HUGE = comptime { let f64 x ← 1.0e39 return x }\nconst f64 Y = HUGE\nmain { let trapping<f32> value ← Y }",
        "const f64 HUGE = comptime { let f64 x ← 1.0e39 return x }\nmain { let trapping<f32> value ← -HUGE }",
        "const f64 HUGE = comptime { let f64 x ← 1.0e39 return x }\nmain { let trapping<f32> value ← HUGE + 0.0 }",
        "const f64 HUGE = comptime { let f64 x ← 1.0e39 return x }\nconst f64 Y = HUGE\nconst f64 Z = Y\nmain { let trapping<f32> value ← 0.0 + -Z }",
        "const f64 HUGE = comptime { let f64 x ← 1.0e39 return x }\nmain { let trapping<f32> value ← HUGE }",
        "const f64 HUGE = comptime { let f64 x ← -1.0e39 return x }\nmain { let trapping<f32> value ← HUGE }",
        "const f64 BAD = comptime { let f64 x ← NaN return x }\nmain { let trapping<f64> bad ← BAD }",
        "const f64 BAD = comptime { let f64 x ← NaN return x }\nmain { let saturating<f64> bad ← BAD }",
        "const f64 BAD = comptime { let f64 x ← NaN return x }\nmain { let trapping<f64> bad ← -BAD }",
        "const f64 BAD = comptime { let f64 x ← ∞ return x }\nmain { let trapping<f64> bad ← BAD }",
        "const f64 BAD = comptime { let f64 x ← ∞ return x }\nconst saturating<f64> bad = BAD\nmain {}",
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nmain { let trapping<f64, 0.0 … 1.0> bad ← -BAD }",
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nconst f64 ALIAS = BAD\nmain { let trapping<f64, 0.0 … 1.0> bad ← ALIAS }",
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nclass Box { let trapping<f64, 0.0 … 1.0> x = BAD }\nmain {}",
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nconst saturating<f64, 0.0 … 1.0> X = BAD\nmain {}",
    ] {
        let errors = analyze_source(&session, "late.fab", source, AnalyzeRequest::default())
            .err()
            .expect("invalid store must fail");
        assert!(
            errors
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::StoreConstantOutOfRange)),
            "{source}: {errors:?}"
        );
    }
    for source in [
        "const f64 X = comptime { let f64 x ← 1.0 return x }\nconst f64 Y = X\nmain { let trapping<f32> good ← Y }",
        "const f64 X = comptime { let f64 x ← 1.0 return x }\nmain { let trapping<f32> good ← -X }",
        "const f64 X = comptime { let f64 x ← 1.0 return x }\nmain { let trapping<f32> good ← X + 0.0 }",
    ] {
        assert!(
            analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok(),
            "{source}"
        );
    }
    for value in ["1.0e39", "-1.0e39"] {
        let source =
            format!("const f64 HUGE = comptime {{ let f64 x ← {value} return x }}\nmain {{ let f32 x ← HUGE }}");
        let errors = analyze_source(&session, "plain.fab", &source, AnalyzeRequest::default())
            .err()
            .expect("plain overflow must fail");
        assert!(
            errors
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ExpressionTypeMismatch)),
            "{errors:?}"
        );
    }
    let source = "const f64 HUGE = comptime { let f64 x ← 1.0e39 return x }\nfn use_value() { let saturating<f32> value ← HUGE }\nmain {}";
    let unit = analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).unwrap();
    let function = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(f) if unit.interner.resolve(f.name) == "use_value" => Some(f),
            _ => None,
        })
        .expect("use_value");
    let crate::hir::HirStatementKind::Local(local) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected local")
    };
    let crate::hir::HirExpressionKind::Conversion {
        target: crate::hir::HirConversionTarget::Type(target),
        implicit: Some(_),
        ..
    } = &local.init.as_ref().unwrap().kind
    else {
        panic!("missing policy store")
    };
    assert!(matches!(
        unit.types.get(*target),
        radix_types::Type::PolicyFloat(radix_types::FloatPolicy::Saturating, radix_types::NumericWidth::F32)
    ));
    let source =
        "const f64 BAD = comptime { let f64 x ← 2.0 return x }\nmain { let saturating<f64, 0.0 … 1.0> ok ← BAD }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source =
        "const f64 X = comptime { let f64 x ← -7.5 return x }\nmain { let trapping<f64, 0.5 … 0.5> good ← X % 2.0 }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source = "const f32 GOOD = comptime { let f32 x ← 16777216.0 let f32 y ← x + 1.0 return y - x }\nmain { let trapping<f32, 0.0 … 1.0> good ← GOOD }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source = "const f64 INF = comptime { let f64 x ← ∞ return x }\nmain { let saturating<f64> ok ← INF }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source = "const f32 X = comptime { let f32 x ← 16777216.0 return x }\nmain { let trapping<f32, 1.0 … 1.0> good ← X + 1.0 - X }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source = "const f32 X = comptime { let f32 x ← 16777216.0 return x }\nconst f32 Y = X + 1.0\nmain { let trapping<f32, 0.0 … 0.0> good ← Y - X }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source = "const trapping<f32> X = comptime { let f32 x ← 16777217.0 return x }\nmain { let trapping<f32, 0.0 … 0.0> good ← X - 16777216.0 }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source = "const f64 X = comptime { let f64 x ← 16777217.0 return x }\nconst f32 Y = X\nmain { let trapping<f32, 0.0 … 0.0> good ← Y - 16777216.0 }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    // The installed dependent constant must use f32 arithmetic, not the f64 carrier.
    let source = "const f32 X = comptime { let f32 x ← 16777216.0 return x }\nconst f32 Y = X + 1.0\nmain {}";
    let unit = analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).unwrap();
    let y = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            crate::hir::HirItemKind::Constant(c) if unit.interner.resolve(c.name) == "Y" => Some(&c.value.kind),
            _ => None,
        })
        .expect("Y");
    assert!(
        matches!(y, crate::hir::HirExpressionKind::Literal(crate::hir::HirLiteral::Float(v)) if *v == 16777216.0),
        "{y:?}"
    );
    let source = "fn dynamic(f64 x) { let trapping<f64, 0.0 … 1.0> y ← x }\nconst f64 GOOD = comptime { let f64 x ← 0.5 return x }\nmain {}";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
    let source =
        "const f64 GOOD = comptime { let f64 x ← 0.5 return x }\nmain { let trapping<f64, 0.0 … 1.0> good ← GOOD }";
    assert!(analyze_source(&session, "late.fab", source, AnalyzeRequest::default()).is_ok());
}
