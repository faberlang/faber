#![cfg(feature = "private-tests")]
//! Reference coalescing examples must reach validated MIR on the CLIF path.

use super::byte_slice_view_pipeline_test::{case_body, with_lowered_case};

#[test]
fn reference_coalesce_cases_reach_validated_mir() {
    for source in [
        include_str!("../../../../corpus/reference/keyword/sponte/call-defaults.fab"),
        include_str!("../../../../corpus/reference/operator-group/vel/vel.fab"),
        include_str!("../../../../corpus/behavior/optional/bare-and-defaulted-parameters/main.fab"),
    ] {
        with_lowered_case(case_body(source), "en", true, |_, _| {});
    }
}

#[test]
fn borrowed_class_list_reduce_reaches_clif() {
    let source = include_str!("../../../../corpus/behavior/collection-closure/list-reduce-ref-class/main.fab");
    with_lowered_case(case_body(source), "en", true, |_, _| {});
}

#[test]
fn borrowed_class_list_reduce_preserves_borrow_checks() {
    use radix_semantic::PassConfig;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_target::Target;
    for (source, expected) in [
        (
            include_str!("../../../../corpus/behavior/collection-closure/list-reduce-ref-reject-write/main.fab"),
            "E1542",
        ),
        (
            include_str!("../../../../corpus/behavior/collection-closure/list-reduce-ref-reject-alias/main.fab"),
            "E1533",
        ),
    ] {
        let body = source.split_once("+++ faber\n").unwrap().1;
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(body, &pack));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id.is_some_and(|id| id.code() == expected)),
            "{:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn fallible_list_tensor_reference_reaches_clif() {
    let source =
        include_str!("../../../../corpus/reference/operator-group/conversion/lista-tensor-length-fallible.fab");
    let body = case_body(source).split_once("main {").unwrap().0;
    let body = format!("{body}\nmain {{}}\n");
    with_lowered_case(&body, "en", true, |_, _| {});
    let mixed = include_str!("../../../../corpus/behavior/lista-tensor-conversio/handled-fault-and-union/main.fab");
    let body = case_body(mixed).split_once("main {").unwrap().0;
    let body = format!("{body}\nmain {{}}\n");
    with_lowered_case(&body, "en", true, |_, _| {});
}
