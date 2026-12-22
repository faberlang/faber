//! prior work: `Fractus` rounding methods (`pavimentum`/`rotunda`/`tectum`/`trunca`)
//! report NaN, ±∞, and out-of-`i64`-range inputs on the error channel, while the
//! glyph twins (`⌊x⌋`, `⌈x⌉`, `⌊x⌉`) keep their infallible/dying lowering.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
use crate::mir::{MirLoweringOptions, MirTerminatorKind, lower_analyzed_unit};

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn run_la(source: &str) -> Result<Vec<String>, String> {
    let full = format!("+++\nlocale = \"la\"\n+++\n{source}\n");
    let out = run_source_clif_jit(&ClifRunRequest::latin("failable-float-round.fab", full));
    if !out.compile_failed && out.exit_code == Some(0) {
        Ok(out.stdout_lines)
    } else {
        Err(format!("exit={:?} stderr={}", out.exit_code, out.stderr))
    }
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn valid_rounding_methods_succeed_in_error_channel_and_fac_cape() {
    let out = run_la(
        r#"
functio prop(fractus x) → signatus ⇥ textus {
    redde x.round()
}

incipit {
    fac {
        nota 2.7.floor()
        sit signatus a ← (-2.3).ceiling()
        nota a
        sit signatus b ← (-2.9).truncate()
        nota b
        nota 2.5.round()
        nota 3.5.round()
        nota prop(4.5)
        sit signatus c ← (-9223372036854775808.0).floor()
        nota c
    } cape e {
        nota "err: " + e
    }
}
"#,
    )
    .expect("valid rounding methods should succeed");
    assert_eq!(out, vec!["2", "-2", "-2", "2", "4", "4", "-9223372036854775808",]);
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn run_en(source: &str) -> Result<Vec<String>, String> {
    let full = format!("+++\nlocale = \"en\"\n+++\n{source}\n");
    let out = run_source_clif_jit(&ClifRunRequest::new("failable-float-round.fab", full).with_locale("en"));
    if !out.compile_failed && out.exit_code == Some(0) {
        Ok(out.stdout_lines)
    } else {
        Err(format!("exit={:?} stderr={}", out.exit_code, out.stderr))
    }
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn explicit_via_rounding_reports_non_finite_and_out_of_range_on_error_channel() {
    let out = run_en(
        r#"
fn prop_floor(f64 x) → signed ⇥ string { return x ↦ signed via floor }
fn prop_round(f64 x) → signed ⇥ string { return x ↦ signed via half_even }
fn prop_ceil(f64 x) → signed ⇥ string { return x ↦ signed via ceil }
fn prop_trunc(f64 x) → signed ⇥ string { return x ↦ signed via trunc }

fn check(f64 x) → string {
    do {
        let signed a ← prop_floor(x)
        let signed b ← prop_round(x)
        let signed c ← prop_ceil(x)
        let signed d ← prop_trunc(x)
        return "ok"
    } catch e {
        return "caught"
    }
}

main {
    let f64 nan ← 0.0 / 0.0
    let f64 pinf ← 1.0 / 0.0
    let f64 ninf ← -1.0 / 0.0
    print check(nan)
    print check(pinf)
    print check(ninf)
    print check(1e30)
    print check(-1e30)
    print check(9223372036854775808.0)

    let signed e1 ← 1e30 ↦ signed via floor ⊥ -1
    let signed e2 ← (0.0 / 0.0) ↦ signed via half_even ⊥ -2
    let signed e3 ← (1.0 / 0.0) ↦ signed via ceil ⊥ -3
    let signed e4 ← (-1e30) ↦ signed via trunc ⊥ -4
    print e1
    print e2
    print e3
    print e4
}
"#,
    )
    .expect("explicit via-rounding errors should be caught");
    assert_eq!(
        out,
        vec![
            "caught", "caught", "caught", "caught", "caught", "caught", "-1", "-2", "-3", "-4",
        ]
    );
}

#[test]
fn rounding_methods_and_glyph_twins_both_lower_without_try_call() {
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let glyph_src = r#"+++
locale = "la"
+++
functio glyph(fractus x) → signatus {
    redde ⌊x⌋ + ⌈x⌉ + ⌊x⌉
}
"#;
    let unit =
        crate::driver::analyze_source(&session, "glyph.fab", glyph_src, crate::driver::AnalyzeRequest::default())
            .expect("glyph source analyzes");
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("glyph source lowers");
    let has_try_call = lowered.validated.program().functions.iter().any(|f| {
        f.blocks
            .iter()
            .any(|b| matches!(b.terminator.kind, MirTerminatorKind::TryCall { .. }))
    });
    assert!(!has_try_call, "glyph twins must not emit TryCall");

    let method_src = r#"+++
locale = "la"
+++
functio method_round(fractus x) → signatus {
    redde x.floor() + x.ceiling() + x.round() + x.truncate()
}
"#;
    let unit =
        crate::driver::analyze_source(&session, "method.fab", method_src, crate::driver::AnalyzeRequest::default())
            .expect("method source analyzes");
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("method source lowers");
    let has_try_call = lowered.validated.program().functions.iter().any(|f| {
        f.blocks
            .iter()
            .any(|b| matches!(b.terminator.kind, MirTerminatorKind::TryCall { .. }))
    });
    assert!(!has_try_call, "rounding methods must not emit TryCall");
}

#[test]
fn hir_targets_emit_infallible_rounding_methods_and_glyphs() {
    // prior work: Give each operation its own native integer destination. Adding
    // several full-range integer results also requires wide integer lowering,
    // which is independent of this check of rounding emission.
    let source = r#"+++
locale = "la"
+++
functio method_rounds(fractus x) {
    sit signatus a ← x.floor()
    sit signatus b ← x.round()
    sit signatus c ← x.ceiling()
    sit signatus d ← x.truncate()
    nota a, b, c, d
}

functio glyph(fractus x) {
    sit signatus a ← ⌊x⌋
    sit signatus b ← ⌈x⌉
    sit signatus c ← ⌊x⌉
    nota a, b, c
}

incipit {
    method_rounds(2.5)
    glyph(2.5)
}
"#;
    for target in [Target::HirRust, Target::HirTypeScript, Target::HirGo, Target::HirPython] {
        let session = Session::new(Config::default().with_target(target));
        let result = crate::driver::compile(
            &session,
            "failable-float-round-hir.fab",
            source,
            ModuleCompileRequest::default(),
        );
        assert!(result.success(), "{target:?} compile failed: {:?}", result.diagnostics);
        let code = match result.output.as_ref().expect("output") {
            crate::Output::Rust(o) => o.code.as_str(),
            crate::Output::TypeScript(o) => o.code.as_str(),
            crate::Output::Go(o) => o.code.as_str(),
            crate::Output::Python(o) => o.code.as_str(),
            crate::Output::Swift(o) => o.code.as_str(),
            _ => unreachable!("unexpected output variant"),
        };
        assert!(
            !code.contains("__faber_glyph_round"),
            "{target:?} leaked __faber_glyph_round into emitted code"
        );
    }
}
