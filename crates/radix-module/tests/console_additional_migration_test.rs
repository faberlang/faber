//! Analyze line-input and grouped-output examples with their explicit console import.

#[test]
fn console_additional_migration_examples() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut failures = Vec::new();
    for case in [
        "corpus/behavior/implied-range/aligned-static-steps-and-empty-axes/main.fab",
        "corpus/behavior/implied-range/comparison-predicates/main.fab",
        "corpus/behavior/implied-range/descending-zero-lists/main.fab",
        "corpus/behavior/implied-range/descending-zero-lockstep/main.fab",
        "corpus/behavior/implied-range/entry-effects/main.fab",
        "corpus/behavior/implied-range/explicit-two-bound-ranges-keep-descending/main.fab",
        "corpus/behavior/implied-range/negative-implied-reductions-take-their-identities/main.fab",
        "corpus/behavior/implied-range/negative-loop-and-reduction-flags/main.fab",
        "corpus/behavior/implied-range/optional-dynamic-negative-and-zero/main.fab",
        "corpus/behavior/implied-range/reduction-bounds-print-before-the-fold/main.fab",
        "corpus/behavior/implied-range/reduction-empty-bound-evaluates-end-and-step/main.fab",
        "corpus/behavior/implied-range/reduction-negative-bound-invalid-step/main.fab",
        "corpus/behavior/implied-range/reduction-nested-arithmetic-bound-runs-once-in-entry-order/main.fab",
        "corpus/behavior/implied-range/written-and-implied-heads-agree/main.fab",
        "corpus/behavior/implied-range/zero-implied-reductions-take-their-identities/main.fab",
        "corpus/behavior/itera-apud/apud-on-plain-list-binds-numerus-index-and-element/main.fab",
        "corpus/behavior/itera-apud/apud-on-tabula-binds-key-and-value/main.fab",
        "corpus/behavior/itera-apud/apud-on-tuple-key-tabula-binds-each-key-part/main.fab",
        "corpus/behavior/itera-apud/matrix-apud-typechecks-element-and-two-coordinates/main.fab",
        "corpus/behavior/itera-apud/rank1-tensor-apud-single-coordinate-typechecks/main.fab",
        "corpus/behavior/itera-apud/rank1-tensor-without-apud-keeps-element-binding/main.fab",
        "corpus/behavior/itera-apud/rank2-tensor-apud-typechecks-element-and-numerus-coordinates/main.fab",
        "corpus/behavior/itera-apud/rank3-tensor-apud-typechecks-three-coordinates/main.fab",
        "corpus/behavior/itera-nested/en-at-coordinates-split-by-clause-and-varia-mutates-all-binders/main.fab",
        "corpus/behavior/itera-nested/en-from-then-range-is-nested-inward/main.fab",
        "corpus/behavior/itera-nested/en-lockstep-clause-nests-before-the-next-clause/main.fab",
        "corpus/behavior/itera-nested/en-one-lockstep-clause-accepts-three-sources/main.fab",
        "corpus/behavior/itera-nested/en-one-lockstep-clause-accepts-two-sources/main.fab",
        "corpus/behavior/itera-nested/en-range-then-from-is-nested-inward/main.fab",
        "corpus/behavior/itera-nested/en-two-from-clauses-make-a-cartesian-nest/main.fab",
        "corpus/behavior/itera-nested/en-two-ranges-make-an-outer-first-product/main.fab",
        "corpus/behavior/itera-nested/la-at-coordinates-split-by-clause-and-varia-mutates-all-binders/main.fab",
        "corpus/behavior/itera-nested/la-from-then-range-is-nested-inward/main.fab",
        "corpus/behavior/itera-nested/la-lockstep-clause-nests-before-the-next-clause/main.fab",
        "corpus/behavior/itera-nested/la-one-lockstep-clause-accepts-three-sources/main.fab",
        "corpus/behavior/itera-nested/la-one-lockstep-clause-accepts-two-sources/main.fab",
        "corpus/behavior/itera-nested/la-range-then-from-is-nested-inward/main.fab",
        "corpus/behavior/itera-nested/la-two-from-clauses-make-a-cartesian-nest/main.fab",
        "corpus/behavior/itera-nested/la-two-ranges-make-an-outer-first-product/main.fab",
        "corpus/reference/keyword/lege/lege-stdin.fab",
        "corpus/reference/keyword/lege/lege.fab",
        "corpus/reference/keyword/lineam/lineam-stdin.fab",
        "corpus/reference/keyword/lineam/lineam.fab",
    ] {
        let path = root.join(case);
        let source = std::fs::read_to_string(&path).expect("read example");
        let session = radix_module::driver::Session::new(radix_module::driver::Config::default());
        match radix_module::program::analyze_prepared_program_path(&session, &path, &source) {
            Ok(unit)
                if unit
                    .diagnostics
                    .iter()
                    .all(|d| d.code.as_deref() != Some("W0064")) => {}
            Ok(unit) => failures.push(format!("{case}: {:?}", unit.diagnostics)),
            Err(errors) => failures.push(format!("{case}: {errors:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
