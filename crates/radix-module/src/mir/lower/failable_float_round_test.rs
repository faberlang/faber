//! Issue #2453: `Fractus` rounding methods (`pavimentum`/`rotunda`/`tectum`/`trunca`)
//! report NaN, ±∞, and out-of-`i64`-range inputs on the error channel, while the
//! glyph twins (`⌊x⌋`, `⌈x⌉`, `⌊x⌉`) keep their infallible/dying lowering.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::mir::{BufferHost, MirLoweringOptions, MirTerminatorKind, lower_analyzed_unit, run_source};

fn run_la(source: &str) -> Result<Vec<String>, String> {
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let full = format!("+++\nlocale = \"la\"\n+++\n{source}\n");
    let mut host = BufferHost::default();
    run_source(&session, "failable-float-round.fab", &full, &mut host)
        .map(|()| host.stdout_lines)
        .map_err(|err| format!("{err:?}"))
}

#[test]
fn valid_rounding_methods_succeed_in_error_channel_and_fac_cape() {
    let out = run_la(
        r#"
functio prop(fractus x) → numerus ⇥ textus {
    redde x.rotunda()
}

incipit {
    fac {
        scribe 2.7.pavimentum()
        sit numerus a ← (-2.3).tectum()
        scribe a
        sit numerus b ← (-2.9).trunca()
        scribe b
        scribe 2.5.rotunda()
        scribe 3.5.rotunda()
        scribe prop(4.5)
        sit numerus c ← (-9223372036854775808.0).pavimentum()
        scribe c
    } cape e {
        scribe "err: " + e
    }
}
"#,
    )
    .expect("valid rounding methods should succeed");
    assert_eq!(out, vec!["2", "-2", "-2", "2", "4", "4", "-9223372036854775808",]);
}

#[test]
fn nan_inf_and_out_of_range_report_on_error_channel_in_fac_cape_and_throws() {
    let out = run_la(
        r#"
functio prop_floor(fractus x) → numerus ⇥ textus { redde x.pavimentum() }
functio prop_round(fractus x) → numerus ⇥ textus { redde x.rotunda() }
functio prop_ceil(fractus x) → numerus ⇥ textus { redde x.tectum() }
functio prop_trunc(fractus x) → numerus ⇥ textus { redde x.trunca() }

functio check(fractus x) → textus {
    fac {
        sit numerus a ← prop_floor(x)
        sit numerus b ← prop_round(x)
        sit numerus c ← prop_ceil(x)
        sit numerus d ← prop_trunc(x)
        redde "ok"
    } cape e {
        redde "caught"
    }
}

incipit {
    sit fractus nan ← 0.0 / 0.0
    sit fractus pinf ← 1.0 / 0.0
    sit fractus ninf ← -1.0 / 0.0
    scribe check(nan)
    scribe check(pinf)
    scribe check(ninf)
    scribe check(1e30)
    scribe check(-1e30)
    scribe check(9223372036854775808.0)

    fac {
        sit numerus a ← 1e30.pavimentum()
        scribe a
    } cape e {
        scribe "direct_floor"
    }
    fac {
        sit numerus b ← (0.0 / 0.0).rotunda()
        scribe b
    } cape e {
        scribe "direct_round"
    }
    fac {
        sit numerus c ← (1.0 / 0.0).tectum()
        scribe c
    } cape e {
        scribe "direct_ceil"
    }
    fac {
        sit numerus d ← (-1e30).trunca()
        scribe d
    } cape e {
        scribe "direct_trunc"
    }
}
"#,
    )
    .expect("failable rounding errors should be caught");
    assert_eq!(
        out,
        vec![
            "caught",
            "caught",
            "caught",
            "caught",
            "caught",
            "caught",
            "direct_floor",
            "direct_round",
            "direct_ceil",
            "direct_trunc",
        ]
    );
}

#[test]
fn rounding_glyph_twins_lower_without_try_call_unlike_rounding_methods() {
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let glyph_src = r#"+++
locale = "la"
+++
functio glyph(fractus x) → numerus {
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
functio method_round(fractus x) → numerus ⇥ textus {
    redde x.pavimentum()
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
    assert!(has_try_call, "rounding method must emit TryCall");
}

#[test]
fn hir_targets_emit_failable_rounding_methods_and_dying_glyphs() {
    let source = r#"+++
locale = "la"
+++
functio prop(fractus x) → numerus ⇥ textus {
    redde x.pavimentum()
}

functio handled(fractus x) → numerus {
    fac {
        redde x.rotunda()
    } cape e {
        redde 0
    }
}

functio glyph(fractus x) → numerus {
    redde ⌊x⌋ + ⌈x⌉ + ⌊x⌉
}

incipit {
    scribe handled(1e30)
    scribe glyph(2.5)
}
"#;
    for target in [
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirPython,
        Target::HirSwift,
        #[cfg(feature = "hir-c")]
        Target::HirC,
    ] {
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
            #[cfg(feature = "hir-c")]
            crate::Output::C(o) => o.code.as_str(),
            _ => unreachable!("unexpected output variant"),
        };
        assert!(
            !code.contains("__faber_glyph_round"),
            "{target:?} leaked __faber_glyph_round into emitted code"
        );
    }
}
