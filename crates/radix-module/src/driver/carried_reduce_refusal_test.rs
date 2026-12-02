//! End-to-end driver refusal and admission tests for carried-state reductions (Part 2, #2123).

use super::{AnalyzeRequest, Config, ModuleCompileRequest, Session, analyze_source, compile};
use crate::codegen::Target;
#[cfg(feature = "hir-rust")]
use crate::diagnostics::DiagnosticId;

const CARRIED_REDUCE_SOURCE: &str = "\
functio summa(lista<numerus> xs) → numerus {
    redde reducta ex xs fer 0 ut acc sit x {
        si x ≺ 0 {
            siste
        }
        redde acc + x
    }
}
";

#[cfg(feature = "hir-rust")]
fn assert_compile_refuses_id(target: Target, expected_id: DiagnosticId) {
    let session = Session::new(Config::default().with_target(target).with_latin_locale());
    let result = compile(&session, "carried.fab", CARRIED_REDUCE_SOURCE, ModuleCompileRequest::default());
    assert!(result.output.is_none(), "expected refusal for {target:?}, got output");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(expected_id)),
        "expected {expected_id:?} ({}) for {target:?}, got: {:?}",
        expected_id.code(),
        result.diagnostics
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn hir_faber_emits_carried_reduce_in_la_and_en() {
    let la_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_latin_locale(),
    );
    let first = compile(
        &la_session,
        "carried.fab",
        CARRIED_REDUCE_SOURCE,
        ModuleCompileRequest::default(),
    );
    let Some(crate::Output::Faber(first_output)) = first.output else {
        panic!("expected HirFaber output, got: {:?}", first.diagnostics);
    };
    let first_code = first_output.code;
    assert!(first_code.contains("reducta ex xs fer 0 ut acc sit x {"), "{first_code}");
    assert!(first_code.contains("siste"), "{first_code}");
    assert!(first_code.contains("redde acc + x"), "{first_code}");

    let second = compile(&la_session, "carried.fab", &first_code, ModuleCompileRequest::default());
    let Some(crate::Output::Faber(second_output)) = second.output else {
        panic!("expected second HirFaber pass, got: {:?}", second.diagnostics);
    };
    assert_eq!(first_code, second_output.code);

    let en_pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load workspace en locale pack");
    let en_session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(en_pack.clone()),
    );
    let en_reemitted = super::reemit_faber(&la_session, &en_pack, "carried.fab", CARRIED_REDUCE_SOURCE);
    let en_code = en_reemitted
        .output
        .as_ref()
        .unwrap_or_else(|| panic!("expected English reemit, got: {:?}", en_reemitted.diagnostics))
        .code
        .clone();
    assert!(en_code.contains("reduce from xs carry 0 as acc let x {"), "{en_code}");
    assert!(en_code.contains("stop"), "{en_code}");
    assert!(en_code.contains("return acc + x"), "{en_code}");

    let en_second = super::reemit_faber(&en_session, &en_pack, "carried.fab", &en_code);
    let en_second_code = &en_second
        .output
        .as_ref()
        .unwrap_or_else(|| panic!("expected second English pass, got: {:?}", en_second.diagnostics))
        .code;
    assert_eq!(&en_code, en_second_code);
}

#[cfg(feature = "hir-rust")]
#[test]
fn hir_rust_refuses_carried_reduce_by_name() {
    assert_compile_refuses_id(Target::HirRust, DiagnosticId::ReductionCarryTargetUnsupportedNotYet);
}

#[cfg(feature = "mir-clif")]
#[test]
fn mir_clif_lowers_and_compiles_carried_reduce() {
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale(),
    );
    let result = compile(&session, "carried.fab", CARRIED_REDUCE_SOURCE, ModuleCompileRequest::default());
    assert!(
        result.diagnostics.iter().all(|diag| !diag.is_error()),
        "expected MirClif compilation to succeed, got diagnostics: {:?}",
        result.diagnostics
    );
    assert!(result.output.is_some(), "expected MirClif output for carried reduce");
}

#[cfg(feature = "mir-core")]
#[test]
fn latin_roundtrip_reference_lowers() {
    let source =
        include_str!("../../../../corpus/reference/concept/reducta-carry-roundtrip-la/reducta-carry-roundtrip-la.fab");
    let source = source.split_once("+++ faber\n").expect("faber section").1;
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFhir)
            .with_latin_locale(),
    );
    let mut analyzed = analyze_source(&session, "roundtrip.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("reference analysis failed: {diagnostics:?}"));
    crate::mir::prepare_mir_lowering_interner(&mut analyzed.interner);
    crate::mir::lower_analyzed_unit(analyzed.application_view(), crate::mir::MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("reference lowering failed: {errors:?}"));
}

/// Satisfies JIT import-name resolution only; the generated program is never called.
#[cfg(feature = "mir-clif")]
extern "C" fn unused_roundtrip_runtime_symbol() {}

/// The whole la carried-reduce reference case must compile through the real clif-jit host
/// path, not only the object engine: parses, analyzes, lowers to MIR, and emits a JIT image.
#[cfg(feature = "mir-clif")]
#[test]
fn latin_roundtrip_reference_emits_clif_jit() {
    let source =
        include_str!("../../../../corpus/reference/concept/reducta-carry-roundtrip-la/reducta-carry-roundtrip-la.fab");
    let source = source.split_once("+++ faber\n").expect("faber section").1;
    let runtime_symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| (symbol.name, unused_roundtrip_runtime_symbol as *const u8))
        .collect();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(runtime_symbols))),
    );
    let result = compile(
        &session,
        "reducta-carry-roundtrip-la.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(result.success(), "la reference refuses on clif-jit: {:?}", result.diagnostics);
    assert!(
        matches!(result.output, Some(crate::Output::ClifJit(_))),
        "la reference emitted no clif-jit output"
    );
}

#[test]
fn neutral_fhir_analysis_accepts_carried_reduce() {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFhir)
            .with_latin_locale(),
    );
    let analyzed = analyze_source(&session, "carried.fab", CARRIED_REDUCE_SOURCE, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("expected neutral analysis to pass: {diagnostics:?}"));
    assert!(
        radix_codegen_shared::reject_carried_reduce(&analyzed.hir, Target::HirFhir).is_ok(),
        "FHIR target must admit CarriedReduce HIR"
    );
}
