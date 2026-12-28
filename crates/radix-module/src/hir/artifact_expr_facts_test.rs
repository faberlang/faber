//! Canonical S-exp and BFAB v1 reload parity for `scaled_contractions` and
//! `tensor_permutations` with no auxiliary proof maps supplied.

use super::*;
use crate::driver::AnalyzeRequest;
use radix_hir_fhir::{
    decode_canonical_bfab, decode_canonical_sexp, encode_canonical_bfab, encode_canonical_sexp_compact,
};

fn corpus_source(raw: &str) -> &str {
    let after_header = raw.split_once("+++ faber\n").expect("faber section").1;
    after_header
        .split_once("\n+++ text stdout")
        .map_or(after_header, |(source, _)| source)
}

fn analyze_standalone_la(source: &str) -> crate::driver::AnalyzedModule {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("locale pack");
    let config = crate::driver::Config::default()
        .with_dev_locale_root()
        .with_target(crate::codegen::Target::HirFhir)
        .with_resolved_locale_pack(pack);
    let session = crate::driver::Session::new(config);
    crate::driver::analyze_source(&session, "main.fab", source, AnalyzeRequest::default())
        .expect("analysis should succeed")
}

#[test]
fn canonical_codecs_reject_stale_missing_and_mismatched_proof_maps() {
    let source = corpus_source(include_str!(
        "../../../../corpus/behavior/scaled-contraction/literal-groups-fuse/main.fab"
    ));
    let live = analyze_standalone_la(source);
    let artifact = crate::hir::serialize::from_analyzed(&live, "hash", "main.fab");
    let compact = encode_canonical_sexp_compact(&artifact).expect("encode compact");
    let bfab = encode_canonical_bfab(&artifact).expect("encode bfab");

    let compact_unit =
        load_canonical_snapshot(decode_canonical_sexp(&compact).expect("decode compact")).expect("reconstruct compact");
    let bfab_unit =
        load_canonical_snapshot(decode_canonical_bfab(&bfab).expect("decode bfab")).expect("reconstruct bfab");

    let (&scaled_id, contract) = live
        .types
        .scaled_contractions
        .iter()
        .next()
        .expect("scaled entry");
    let mut stale = live.types.scaled_contractions.clone();
    stale.insert(scaled_id + 1, contract.clone());
    let mut mismatched = live.types.scaled_contractions.clone();
    let mut flipped = contract.clone();
    flipped.orientation = radix_types::scaled_contraction::ScaledOrientation::TransposedLeft;
    mismatched.insert(scaled_id, flipped);

    for (codec, unit) in [("compact", &compact_unit), ("bfab", &bfab_unit)] {
        let missing = crate::semantic::artifact_expr_facts::validate_artifact_expr_facts(
            &unit.hir,
            &unit.types,
            &unit.interner,
            &FxHashMap::default(),
            &unit.types.tensor_permutations,
        )
        .expect_err("missing map must fail");
        let stale_err = crate::semantic::artifact_expr_facts::validate_artifact_expr_facts(
            &unit.hir,
            &unit.types,
            &unit.interner,
            &stale,
            &unit.types.tensor_permutations,
        )
        .expect_err("stale id must fail");
        let mismatch_err = crate::semantic::artifact_expr_facts::validate_artifact_expr_facts(
            &unit.hir,
            &unit.types,
            &unit.interner,
            &mismatched,
            &unit.types.tensor_permutations,
        )
        .expect_err("mismatched contract must fail");

        assert_eq!(missing.issue, "missing_scaled_contraction", "{codec}");
        assert_eq!(stale_err.issue, "stale_scaled_contraction", "{codec}");
        assert_eq!(mismatch_err.issue, "mismatched_scaled_contraction", "{codec}");
    }
}
