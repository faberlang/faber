//! Exact contextual rational literals through the analyzed FHIR pipeline.
use crate::codegen::{Target, generate_from_analyzed};
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::locale::{KeywordSurface, latin_locale_pack};

#[test]
fn rational_literals_round_trip_and_print() {
    let source = "functio take(rationalis x) → rationalis { redde x }\n\
        functio a() → rationalis { redde 0.1 }\n\
        functio b() → rationalis { redde 1.25e-3 }\n\
        functio c() → rationalis { redde -0.0 }\n\
        functio d() → rationalis { redde -18446744073709551616 }\n\
        functio e() → rationalis { redde take(0.1) }";
    let session = Session::new(Config::default().with_latin_locale());
    let original = analyze_source(&session, "rational.fab", source, AnalyzeRequest::default()).expect("analysis");
    for token in ["∞", "NaN"] {
        let bad = format!("functio bad() → rationalis {{ redde {token} }}");
        assert!(
            analyze_source(&session, "bad.fab", &bad, AnalyzeRequest::default()).is_err(),
            "nonfinite rational reached FHIR: {token}"
        );
    }
    let artifact = crate::hir::serialize::from_analyzed(&original, "test", "rational.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let decoded = radix_hir_fhir::decode_sexp(&text).expect("decode FHIR");
    assert_eq!(decoded.hir, artifact.hir);
    let unit = crate::hir::artifact::load_hir_sexp(&text).expect("load FHIR");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let crate::Output::Faber(output) = generate_from_analyzed(Target::HirFaber, &unit, &surface).unwrap() else {
        panic!("Faber")
    };
    for spelling in ["0.1", "1.25e-3", "-0.0", "-18446744073709551616"] {
        assert!(output.code.contains(spelling), "lost {spelling}: {}", output.code);
    }
    analyze_source(&session, "again.fab", &output.code, AnalyzeRequest::default()).expect("reanalyze printed source");
}
