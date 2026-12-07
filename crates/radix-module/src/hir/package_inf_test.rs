//! inf track U2: portable analyzed HIR carries the unbounded
//! integer and its four authored spellings. The FHIR presentation validator
//! admits the `wrapping<inf>` / `saturating<inf>` levels over the one `inf`
//! witness, and a loaded unit re-emits the author's spelling.

use crate::codegen::{Target, generate_from_analyzed};
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::locale::{KeywordSurface, latin_locale_pack};

const INF_SOURCE: &str = r"
functio tere(inf a, exactus<inf> b, modulus<inf> c, saturatus<inf> d) → inf {
    sit inf plain ← a
    sit exactus<inf> t ← b
    sit modulus<inf> w ← c
    sit saturatus<inf> s ← d
    redde plain
}
";

#[test]
fn an_inf_module_round_trips_through_portable_hir_with_its_spellings() {
    let session = Session::new(Config::default().with_latin_locale());
    let analysis =
        analyze_source(&session, "main.fab", INF_SOURCE, AnalyzeRequest::default()).expect("analyze inf source");
    let artifact = crate::hir::serialize::from_analyzed(&analysis, "sha256:inf", "main.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("encode artifact");
    let unit = crate::hir::artifact::load_fhir_sexp(&text).expect("the presentation validator must admit inf levels");

    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let crate::Output::Faber(output) =
        generate_from_analyzed(Target::HirFaber, &unit, &surface).expect("faber re-emit")
    else {
        panic!("expected Faber output");
    };
    for spelling in [
        "inf a",
        "exactus<inf> b",
        "modulus<inf> c",
        "saturatus<inf> d",
        "sit exactus<inf> t",
        "sit modulus<inf> w",
        "sit saturatus<inf> s",
    ] {
        assert!(output.code.contains(spelling), "lost `{spelling}`:\n{}", output.code);
    }
}
