use super::{RefusalClass, judge_compile_failure, load_suite};
use radix::module::driver::{AnalyzeRequest, Session, analyze_source};
use std::path::Path;

#[test]
fn go_target_diagnostics_are_designed_refusals() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let suite = load_suite(&suite, "go").unwrap_or_else(|error| panic!("{error}"));
    let cases = [
        ("list-b8/conversio-octeti-to-octeti-decline", "E1430"),
        ("list-b8/conversio-octeti-to-textus-decline", "E1430"),
        ("list-b8/literal-invalid-char-reject", "E1215"),
        ("list-b8/literal-odd-reject", "E1216"),
        ("list-b8/literal-template-reject", "E1217"),
        ("list-b8/octetus-retired-reject", "E0528"),
        (
            "list-t-size-lo-dot-dot-hi/ranged-length-empty-reject",
            "E1238",
        ),
        (
            "list-t-size-lo-dot-dot-hi/ranged-length-literal-reject",
            "E1238",
        ),
        (
            "list-t-size-lo-dot-dot-hi/ranged-length-named-bound-reject",
            "E0719",
        ),
        (
            "list-t-size-lo-dot-dot-hi/ranged-length-negative-reject",
            "E0718",
        ),
        (
            "list-t-size-lo-dot-dot-hi/ranged-length-policy-word-reject",
            "E0720",
        ),
        (
            "list-t-size-lo-dot-dot-hi/ranged-length-range-empty-reject",
            "E0721",
        ),
        ("list-t-size-lo-dot-dot-hi/size-bare-range-reject", "E0657"),
        (
            "list-t-size-lo-ellipsis-float/size-unbounded-kernel-reject",
            "E0694",
        ),
        ("list-t-size-n/size-bare-count-reject", "E0657"),
        ("list-t-size-n/size-bare-hole-reject", "E0593"),
        ("lista/divide-reject", "E1189"),
        ("lista/elementwise-comparison-bits-reject", "E1186"),
        ("lista/exact-bound-lattice-decline", "E1187"),
        ("lista/index-numerus-reject", "E1095"),
        ("lista/index-requires-collection-reject", "E1169"),
        ("lista/multiply-reject", "E1190"),
        ("lista/spread-source-reject", "E1096"),
        ("lista/text-index-type-reject", "E1293"),
        ("lista/unknown-method-reject", "E0547"),
    ];
    let session = Session::new(
        super::external::corpus_locale_base().with_target(radix::module::Target::HirGo),
    );
    for (suffix, expected) in cases {
        let id = format!("reject/{suffix}.fab");
        let case = suite.cases.iter().find(|case| case.id == id).expect(&id);
        assert_eq!(case.target.reject_tokens, [expected], "{id}");
        let source = std::fs::read_to_string(&case.input).expect(&id);
        let name = case.input.display().to_string();
        let diagnostics = match analyze_source(&session, &name, &source, AnalyzeRequest::default())
        {
            Err(diagnostics) => diagnostics,
            Ok(_) => panic!("{id}: Go must reject"),
        };
        let rendered = super::external::emit_diagnostic_summaries(&diagnostics);
        assert!(rendered.contains(expected), "{id}: {rendered}");
        assert_eq!(
            judge_compile_failure(case, &rendered),
            (
                "refused",
                Some(expected.to_owned()),
                Some(RefusalClass::Designed)
            ),
            "{id}: {rendered}"
        );
        assert_eq!(judge_compile_failure(case, "E9999").0, "fail", "{id}");
    }
}
