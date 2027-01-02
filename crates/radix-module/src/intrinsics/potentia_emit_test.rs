//! F9 ruling 28 and unit pot2: float `potentia` is IEEE `pow` on every source
//! backend, and integer `potentia` traps on a negative exponent.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

const FLOAT_POW: &str = r"incipit {
    sit fractus b ← -8.0
    sit fractus r ← b.power(0.5)
    nota r
    nota 2.0.power(3.0)
}";

const FLOAT_LITERAL_POW: &str = r"incipit {
    sit fractus r ← 2.0.power(3.0)
    nota r
}";

fn compile(target: Target, source: &str) -> crate::Output {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default());
    assert!(result.success(), "compilation failed: {:?}", result.diagnostics);
    result.output.expect("output")
}

/// The `issue` diagnostic args a compile reports, for compile-reject pins.
fn issues(source: &str, target: Target) -> Vec<String> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default());
    result
        .diagnostics
        .iter()
        .flat_map(|diagnostic| {
            diagnostic
                .args
                .iter()
                .filter(|arg| arg.name == "issue")
                .map(|arg| arg.value.clone())
        })
        .collect()
}

#[test]
fn superscript_powers_split_infallible_mir_from_failable_power_method() {
    let float_pairs = [
        (
            "float_pow_neg1",
            "functio f(fractus x) → fractus ⇥ textus { redde x⁻¹ }\n",
            "functio f(fractus x) → fractus ⇥ textus { redde x.power(-1) }\n",
        ),
        (
            "f32_pow2",
            "functio f(f32 x) → f32 ⇥ textus { redde x² }\n",
            "functio f(f32 x) → f32 ⇥ textus { redde x.power(2) }\n",
        ),
    ];
    let integer_pairs = [
        (
            "int_pow2",
            "functio f(signatus x) → signatus ⇥ textus { redde x² }\n",
            "functio f(signatus x) → signatus ⇥ textus { redde x.power(2) }\n",
        ),
        (
            "int_pow10",
            "functio f(signatus x) → signatus ⇥ textus { redde x¹⁰ }\n",
            "functio f(signatus x) → signatus ⇥ textus { redde x.power(10) }\n",
        ),
        (
            "u8_pow2",
            "functio f(u8 x) → u8 ⇥ textus { redde x² }\n",
            "functio f(u8 x) → u8 ⇥ textus { redde x.power(2) }\n",
        ),
        (
            "u8_pow10",
            "functio f(u8 x) → u8 ⇥ textus { redde x¹⁰ }\n",
            "functio f(u8 x) → u8 ⇥ textus { redde x.power(10) }\n",
        ),
        (
            "const_2_pow10_u8",
            "functio f() → u8 ⇥ textus { redde 2¹⁰ }\n",
            "functio f() → u8 ⇥ textus { redde 2.power(10) }\n",
        ),
        (
            "inf_pow10",
            "functio f(inf x) → inf ⇥ textus { redde x¹⁰ }\n",
            "functio f(inf x) → inf ⇥ textus { redde x.power(10) }\n",
        ),
        (
            "mod_u8_pow10",
            "functio f(modulus<u8> x) → modulus<u8> ⇥ textus { redde x¹⁰ }\n",
            "functio f(modulus<u8> x) → modulus<u8> ⇥ textus { redde x.power(10) }\n",
        ),
        (
            "sat_u8_pow10",
            "functio f(saturatus<u8> x) → saturatus<u8> ⇥ textus { redde x¹⁰ }\n",
            "functio f(saturatus<u8> x) → saturatus<u8> ⇥ textus { redde x.power(10) }\n",
        ),
        (
            "d64_pow2",
            "functio f(d64 x) → d64 ⇥ textus { redde x² }\n",
            "functio f(d64 x) → d64 ⇥ textus { redde x.power(2) }\n",
        ),
        (
            "d64_pow2_to_i64_via_half_even",
            "functio f(d64 x) → i64 ⇥ textus { redde x² ↦ i64 via half_even }\n",
            "functio f(d64 x) → i64 ⇥ textus { redde x.power(2) ↦ i64 via half_even }\n",
        ),
        (
            "decimal_bits_pow2",
            "functio f(decimalis[32, 2] x) → decimalis[32, 2] ⇥ textus { redde x² }\n",
            "functio f(decimalis[32, 2] x) → decimalis[32, 2] ⇥ textus { redde x.power(2) }\n",
        ),
    ];

    let lower = |label: &str, src: &str| {
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirRust),
        );
        let unit = crate::driver::analyze_source(&session, "<test>", src, crate::driver::AnalyzeRequest::default())
            .unwrap_or_else(|e| panic!("{label}: analysis failed: {e:?}"));
        crate::mir::dump_analyzed_unit(unit.application_view())
            .unwrap_or_else(|e| panic!("{label}: MIR lowering failed: {e:?}"))
    };

    for (label, sup_src, method_src) in float_pairs {
        let sup_mir = lower(label, sup_src);
        let method_mir = lower(label, method_src);
        assert_eq!(sup_mir, method_mir, "{label}: float MIR dump diverged");
    }

    for (label, sup_src, method_src) in integer_pairs {
        let sup_mir = lower(label, sup_src);
        let method_mir = lower(label, method_src);
        assert!(
            sup_mir.contains("= call f1(") && !sup_mir.contains("try_call f1("),
            "{label}: direct superscript must emit infallible call:\n{sup_mir}"
        );
        assert!(
            sup_mir.contains("runtime panic(") && !sup_mir.contains("return_error"),
            "{label}: direct superscript helper must panic with no return_error:\n{sup_mir}"
        );
        assert!(
            method_mir.contains("try_call f1(") && method_mir.contains("return_error"),
            "{label}: explicit .power() must emit try_call + return_error:\n{method_mir}"
        );
    }
}

#[test]
fn superscript_power_backend_gaps_match_explicit_power_method() {
    // External C emitter unavailable in unit tests, and pre-existing diagnostic parity holds.
    for (sup_src, method_src) in [
        (
            "functio f(signatus x) → signatus ⇥ textus { redde x² }\n",
            "functio f(signatus x) → signatus ⇥ textus { redde x.power(2) }\n",
        ),
        (
            "functio f(d64 x) → d64 ⇥ textus { redde x² }\n",
            "functio f(d64 x) → d64 ⇥ textus { redde x.power(2) }\n",
        ),
    ] {
        assert_eq!(
            issues(sup_src, Target::HirC),
            issues(method_src, Target::HirC),
            "C target diagnostics diverged"
        );
    }

    // Pre-existing MIR lowering gaps: bare `decimalis` (`Primitive::Decimal`) and `rationalis`
    // (`Type::Rational`) typecheck identically for both spellings and fail identically in MIR
    // lowering (`unsupported_mir_lowering_method_call_before_runtime_provider_mir_lowering_not_yet`).
    for (label, sup_src, method_src) in [
        (
            "decimal_pow2",
            "functio f(decimalis x) → decimalis ⇥ textus { redde x² }\n",
            "functio f(decimalis x) → decimalis ⇥ textus { redde x.power(2) }\n",
        ),
        (
            "rational_pow_neg1",
            "functio f(rationalis x) → rationalis { redde x⁻¹ }\n",
            "functio f(rationalis x) → rationalis { redde x.power(-1) }\n",
        ),
    ] {
        let lower_res = |src: &str| {
            let session = Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(Target::HirRust),
            );
            let unit = crate::driver::analyze_source(&session, "<test>", src, crate::driver::AnalyzeRequest::default())
                .unwrap_or_else(|e| panic!("{label}: analysis failed: {e:?}"));
            crate::mir::dump_analyzed_unit(unit.application_view())
        };
        let sup_err = lower_res(sup_src).expect_err("expected pre-existing MIR gap");
        let method_err = lower_res(method_src).expect_err("expected pre-existing MIR gap");
        let sup_sig: Vec<(&str, &str)> = sup_err
            .iter()
            .map(|e| (e.issue.as_str(), e.message.as_str()))
            .collect();
        let method_sig: Vec<(&str, &str)> = method_err
            .iter()
            .map(|e| (e.issue.as_str(), e.message.as_str()))
            .collect();
        assert_eq!(sup_sig, method_sig, "{label}: MIR error diverged");
    }
}
