//! Issue #2453: `Fractus` rounding methods (`pavimentum`/`rotunda`/`tectum`/`trunca`)
//! report NaN, ±∞, and out-of-`i64`-range inputs on the error channel, while the
//! glyph twins (`⌊x⌋`, `⌈x⌉`, `⌊x⌉`) keep their infallible/dying lowering.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
#[cfg(feature = "interpreter")]
use crate::mir::BufferHost;
#[cfg(feature = "interpreter")]
use crate::mir::run_source;
use crate::mir::{MirLoweringOptions, MirTerminatorKind, lower_analyzed_unit};

#[cfg(feature = "interpreter")]
fn run_la(source: &str) -> Result<Vec<String>, String> {
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let full = format!("+++\nlocale = \"la\"\n+++\n{source}\n");
    let mut host = BufferHost::default();
    run_source(&session, "failable-float-round.fab", &full, &mut host)
        .map(|()| host.stdout_lines)
        .map_err(|err| format!("{err:?}"))
}

#[cfg(feature = "interpreter")]
#[test]
fn valid_rounding_methods_succeed_in_error_channel_and_fac_cape() {
    let out = run_la(
        r#"
functio prop(fractus x) → numerus ⇥ textus {
    redde x.round()
}

incipit {
    fac {
        scribe 2.7.floor()
        sit numerus a ← (-2.3).ceiling()
        scribe a
        sit numerus b ← (-2.9).truncate()
        scribe b
        scribe 2.5.round()
        scribe 3.5.round()
        scribe prop(4.5)
        sit numerus c ← (-9223372036854775808.0).floor()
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

#[cfg(feature = "interpreter")]
fn run_en(source: &str) -> Result<Vec<String>, String> {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("en pack should load");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirStepper)
            .with_locale_pack(pack),
    );
    let full = format!("+++\nlocale = \"en\"\n+++\n{source}\n");
    let mut host = BufferHost::default();
    run_source(&session, "failable-float-round.fab", &full, &mut host)
        .map(|()| host.stdout_lines)
        .map_err(|err| format!("{err:?}"))
}

#[cfg(feature = "interpreter")]
#[test]
fn explicit_via_rounding_reports_non_finite_and_out_of_range_on_error_channel() {
    let out = run_en(
        r#"
fn prop_floor(f64 x) → int ⇥ string { return x ↦ int via floor }
fn prop_round(f64 x) → int ⇥ string { return x ↦ int via half_even }
fn prop_ceil(f64 x) → int ⇥ string { return x ↦ int via ceil }
fn prop_trunc(f64 x) → int ⇥ string { return x ↦ int via trunc }

fn check(f64 x) → string {
    do {
        let int a ← prop_floor(x)
        let int b ← prop_round(x)
        let int c ← prop_ceil(x)
        let int d ← prop_trunc(x)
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

    let int e1 ← 1e30 ↦ int via floor ⊥ -1
    let int e2 ← (0.0 / 0.0) ↦ int via half_even ⊥ -2
    let int e3 ← (1.0 / 0.0) ↦ int via ceil ⊥ -3
    let int e4 ← (-1e30) ↦ int via trunc ⊥ -4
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
functio method_round(fractus x) → numerus {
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
    // #5695: Give each operation its own native integer destination. Adding
    // several full-range integer results also requires wide integer lowering,
    // which is independent of this check of rounding emission.
    let source = r#"+++
locale = "la"
+++
functio method_rounds(fractus x) {
    sit numerus a ← x.floor()
    sit numerus b ← x.round()
    sit numerus c ← x.ceiling()
    sit numerus d ← x.truncate()
    nota a, b, c, d
}

functio glyph(fractus x) {
    sit numerus a ← ⌊x⌋
    sit numerus b ← ⌈x⌉
    sit numerus c ← ⌊x⌉
    nota a, b, c
}

incipit {
    method_rounds(2.5)
    glyph(2.5)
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
