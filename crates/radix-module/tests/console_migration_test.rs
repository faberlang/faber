//! Analyze migrated examples through ordinary import preparation and type checking.

#[test]
fn console_migration_examples_analyze() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for case in [
        "lib/norma/exempla/stdlib-nativum/mathesis.fab",
        "corpus/reference/conformance/anchors/anchors.fab",
        "corpus/reference/conformance/approx-f32-integer-llvm-regression/approx-f32-integer-llvm-regression.fab",
        "corpus/reference/conformance/capture-groups/capture-groups.fab",
        "corpus/reference/conformance/case-folding/case-folding.fab",
        "corpus/reference/conformance/dot-multiline/dot-multiline.fab",
        "corpus/reference/conformance/empty-match/empty-match.fab",
        "corpus/reference/conformance/flags/flags.fab",
        "corpus/reference/conformance/group-repeat/group-repeat.fab",
        "corpus/reference/conformance/line-terminators/line-terminators.fab",
        "corpus/reference/conformance/named-groups/named-groups.fab",
        "corpus/reference/conformance/offsets/offsets.fab",
        "corpus/reference/conformance/reject-backreference/reject-backreference.fab",
        "corpus/reference/conformance/reject-construct/reject-construct.fab",
        "corpus/reference/conformance/reject-flag/reject-flag.fab",
        "corpus/reference/conformance/reject-lookaround/reject-lookaround.fab",
        "corpus/reference/conformance/split-edges/split-edges.fab",
        "corpus/reference/conformance/unicode-classes/unicode-classes.fab",
        "corpus/reference/conformance/word-boundary/word-boundary.fab",
        "corpus/behavior/decimal-projection-compare/a-tuple-position-compares-exactly/main.fab",
        "corpus/behavior/decimal-projection-compare/two-projected-decimals-compare-by-value/main.fab",
        "corpus/product/c-package-linkage/main.fab",
        "corpus/product/closure-capture-across-modules/main.fab",
        "corpus/product/closure-captured-from-the-entry-runs-in-another-module/main.fab",
        "corpus/product/const-index-across-modules/main.fab",
        "corpus/product/const-initializer-reads-a-module-private-const/main.fab",
        "corpus/product/const-initializer-reads-sibling-consts/main.fab",
        "corpus/product/const-list-membership-across-modules/main.fab",
        "corpus/product/cross-module-applied-size-field-projection/main.fab",
        "corpus/product/float-const-import-selective/main.fab",
        "corpus/product/generic-class-import/main.fab",
        "corpus/product/imported-call-and-const-in-a-function/main.fab",
        "corpus/product/imported-class-defaults/main.fab",
        "corpus/product/imported-failable-method-keeps-its-handler/main.fab",
        "corpus/product/imported-generic-edge-policy/main.fab",
        "corpus/product/imported-generic-mut-parameter-write-through/main.fab",
        "corpus/product/imported-symbolic-pin-at-the-declared-shape/main.fab",
        "corpus/product/imported-symbolic-pin-with-the-wrong-count-is-catchable/main.fab",
        "corpus/product/imported-type-checks-match-list-and-map-carriers/main.fab",
        "corpus/product/kernel-cluster-diffusion/src/main.fab",
        "corpus/product/kernel-dot-product/src/main.fab",
        "corpus/product/kernel-fused-softmax/src/main.fab",
        "corpus/product/kernel-heat2d/src/main.fab",
        "corpus/product/kernel-scale-add/src/main.fab",
        "corpus/product/local-method-and-import-function-share-a-name/main.fab",
        "corpus/product/local-name-shadowing-an-import-binding/main.fab",
        "corpus/product/module-literal-text/main.fab",
        "corpus/product/module-qualified-names/main.fab",
        "corpus/product/nested-method-calls-across-modules/main.fab",
        "corpus/product/private-nominal-same-name/main.fab",
        "corpus/product/rust-imported-error-first/main.fab",
        "corpus/product/transitive-generic-kernel-reach/main.fab",
        "corpus/product/imported-record-layout/main.fab",
        "corpus/product/contract-import/main.fab",
        "corpus/product/reader-locale/th-TH/twins/main.la.fab",
        "corpus/product/cli-mounted-command-runs/main.fab",
        "corpus/product/kernel-native-access-regressions/src/main.fab",
    ] {
        let path = root.join(case);
        let source = std::fs::read_to_string(&path).expect("read example");
        let session = radix_module::driver::Session::new(radix_module::driver::Config::default());
        let unit = radix_module::program::analyze_prepared_program_path(&session, &path, &source)
            .unwrap_or_else(|errors| panic!("{case}: {errors:?}"));
        assert!(
            unit.diagnostics
                .iter()
                .all(|d| d.code.as_deref() != Some("W0064")),
            "{case}: {:?}",
            unit.diagnostics
        );
    }
}
