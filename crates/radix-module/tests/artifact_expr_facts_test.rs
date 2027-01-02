//! Full-package canonical S-exp and BFAB v1 reload parity for corpus
//! `scaled_contractions` and `tensor_permutations` cases, with no auxiliary
//! proof maps supplied.

#![cfg(feature = "hir-fhir")]

use radix_hir_fhir::{
    decode_canonical_bfab, decode_canonical_sexp, encode_canonical_bfab, encode_canonical_sexp_compact,
};
use std::path::PathBuf;

fn corpus_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn analyze_corpus_hir_fhir(rel: &str) -> radix_module::driver::AnalyzedModule {
    use faber_cli::package::{self, KernelPolicy};
    let path = corpus_path(rel);
    let cfg = package::product_locale_base().with_target(radix_target::Target::HirFhir);
    let cfg = KernelPolicy::default().apply(cfg, Some(&path));
    let (mut graph, _cache) =
        radix_program::analyze::analyze_package_retaining_library_cache(&cfg, &path, &package::faber_analysis_seams())
            .unwrap_or_else(|diags| panic!("{rel} analysis failed: {diags:?}"));
    let entry = graph.entry.clone().expect("entry module");
    graph.nodes.remove(&entry).expect("entry node").analysis
}

fn assert_corpus_both_canonical_codecs_match_live(rel: &str, min_scaled: usize, min_perms: usize) {
    let live = analyze_corpus_hir_fhir(rel);
    assert!(
        live.types.scaled_contractions.len() >= min_scaled,
        "{rel}: expected >= {min_scaled} scaled contractions, got {:?}",
        live.types.scaled_contractions
    );
    assert!(
        live.types.tensor_permutations.len() >= min_perms,
        "{rel}: expected >= {min_perms} tensor permutations, got {:?}",
        live.types.tensor_permutations
    );

    let artifact = radix_module::hir::serialize::from_analyzed(&live, "hash", rel);
    let compact = encode_canonical_sexp_compact(&artifact).expect("encode compact");
    let bfab = encode_canonical_bfab(&artifact).expect("encode bfab");

    let from_compact = radix_module::hir::artifact::load_canonical_snapshot(
        decode_canonical_sexp(&compact).unwrap_or_else(|e| panic!("{rel}: decode compact: {e:?}")),
    )
    .unwrap_or_else(|e| panic!("{rel}: reconstruct compact: {e:?}"));
    let from_bfab = radix_module::hir::artifact::load_canonical_snapshot(
        decode_canonical_bfab(&bfab).unwrap_or_else(|e| panic!("{rel}: decode bfab: {e:?}")),
    )
    .unwrap_or_else(|e| panic!("{rel}: reconstruct bfab: {e:?}"));

    for (codec, reloaded) in [("compact", &from_compact), ("bfab", &from_bfab)] {
        assert_eq!(
            reloaded.types.scaled_contractions.len(),
            live.types.scaled_contractions.len(),
            "{rel} ({codec}): scaled_contractions count mismatch"
        );
        for (&id, want) in &live.types.scaled_contractions {
            let got = reloaded
                .types
                .scaled_contractions
                .get(&id)
                .expect("missing scaled contraction id");
            assert!(
                radix_module::semantic::artifact_expr_facts::scaled_contraction_eq(&reloaded.types, got, want,),
                "{rel} ({codec}): scaled_contraction mismatch at id {id}: got={got:?}, want={want:?}"
            );
        }
        assert_eq!(
            reloaded.types.tensor_permutations, live.types.tensor_permutations,
            "{rel} ({codec}): tensor_permutations mismatch"
        );
        radix_module::semantic::artifact_expr_facts::validate_artifact_expr_facts(
            &reloaded.hir,
            &reloaded.types,
            &reloaded.interner,
            &live.types.scaled_contractions,
            &live.types.tensor_permutations,
        )
        .unwrap_or_else(|err| panic!("{rel} ({codec}): validation failed: {err:?}"));
    }
}

#[test]
fn scaled_contraction_corpus_cases_roundtrip_both_canonical_codecs() {
    assert_corpus_both_canonical_codecs_match_live(
        "corpus/behavior/scaled-contraction/literal-groups-execute/main.fab",
        2,
        0,
    );
    assert_corpus_both_canonical_codecs_match_live(
        "corpus/behavior/scaled-contraction/literal-groups-fuse/main.fab",
        1,
        0,
    );
}

#[test]
fn tensor_permute_corpus_cases_roundtrip_both_canonical_codecs() {
    for (rel, min_perms) in [
        ("corpus/behavior/tensor/tensor-permute-rank-three-runner/main.fab", 2),
        (
            "corpus/behavior/tensor/tensor-permute-and-two-axis-transpose-typecheck/main.fab",
            3,
        ),
        ("corpus/behavior/tensor/tensor-permute-kernel-runner/main.fab", 1),
    ] {
        assert_corpus_both_canonical_codecs_match_live(rel, 0, min_perms);
    }

    // These two corpus fixtures import `norma:tensor`, whose carried provider
    // currently trips the pre-existing `artifact_portable_validity` check
    // (`incomplete expression in analyzed unit`) before `restore_artifact_expr_facts`
    // runs. Verify both that pre-existing gate and direct reconstruction parity.
    for (rel, min_perms) in [
        ("corpus/behavior/tensor/tensor-permute-composed-views-runner/main.fab", 2),
        ("corpus/behavior/tensor/tensor-permute-transpose-concat-runner/main.fab", 1),
    ] {
        let live = analyze_corpus_hir_fhir(rel);
        assert!(live.types.tensor_permutations.len() >= min_perms, "{rel}");
        let artifact = radix_module::hir::serialize::from_analyzed(&live, "hash", rel);
        let compact = encode_canonical_sexp_compact(&artifact).expect("encode compact");
        let err = match radix_module::hir::artifact::load_canonical_snapshot(
            decode_canonical_sexp(&compact).expect("decode compact"),
        ) {
            Ok(_) => panic!("{rel}: expected pre-existing portable-validity failure"),
            Err(err) => err,
        };
        assert!(
            matches!(err, radix_hir_fhir::HirArtifactError::MalformedSnapshot { kind: "HIR", .. }),
            "{rel}: unexpected error: {err:?}"
        );
        let mut rebuilt = live.types.clone();
        rebuilt.scaled_contractions.clear();
        rebuilt.tensor_permutations.clear();
        radix_module::semantic::artifact_expr_facts::restore_artifact_expr_facts(
            &live.hir,
            &mut rebuilt,
            &live.interner,
        )
        .unwrap_or_else(|err| panic!("{rel}: restore failed: {err:?}"));
        assert_eq!(rebuilt.tensor_permutations, live.types.tensor_permutations, "{rel}");
    }
}

#[test]
fn absence_aware_predicates_corpus_cases_roundtrip_both_canonical_codecs() {
    for rel in [
        "corpus/behavior/query-absence-predicates/accept-en/main.fab",
        "corpus/behavior/query-absence-predicates/accept-none-context-en/main.fab",
    ] {
        let live = analyze_corpus_hir_fhir(rel);
        assert!(
            !live.types.absence_aware_predicates.is_empty(),
            "{rel}: expected non-empty absence_aware_predicates"
        );
        let artifact = radix_module::hir::serialize::from_analyzed(&live, "hash", rel);
        let compact = encode_canonical_sexp_compact(&artifact).expect("encode compact");
        let bfab = encode_canonical_bfab(&artifact).expect("encode bfab");

        let from_compact = radix_module::hir::artifact::load_canonical_snapshot(
            decode_canonical_sexp(&compact).unwrap_or_else(|e| panic!("{rel}: decode compact: {e:?}")),
        )
        .unwrap_or_else(|e| panic!("{rel}: reconstruct compact: {e:?}"));
        let from_bfab = radix_module::hir::artifact::load_canonical_snapshot(
            decode_canonical_bfab(&bfab).unwrap_or_else(|e| panic!("{rel}: decode bfab: {e:?}")),
        )
        .unwrap_or_else(|e| panic!("{rel}: reconstruct bfab: {e:?}"));

        for (codec, reloaded) in [("compact", &from_compact), ("bfab", &from_bfab)] {
            assert_eq!(
                reloaded.types.absence_aware_predicates, live.types.absence_aware_predicates,
                "{rel} ({codec}): absence_aware_predicates mismatch"
            );
        }
    }
}
