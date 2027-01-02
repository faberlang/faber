use super::selection::{DomainTable, SelectionError, Selectors, select};
use super::{Case, Outcome, TargetExpectation, device_misuse, load_suite};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Duration;

fn case(id: &str, category: Option<&str>) -> Case {
    Case {
        needs_device_only: false,
        implicit_library: false,
        id: id.to_owned(),
        category: category.map(str::to_owned),
        domain: None,
        dir: PathBuf::new(),
        input: PathBuf::new(),
        args: Vec::new(),
        file_oracles: Vec::new(),
        stdin: None,
        expect: None,
        target: TargetExpectation {
            outcome: Outcome::Pass,
            group_declared_noop: false,
            phase: None,
            args: None,
            device_mode: None,
            engine: None,
            threads: None,
            reason: None,
            timeout_secs: None,
            accepts: false,
            rejects: false,
            reject_tokens: Vec::new(),
            expect: None,
        },
        timeout: Duration::from_secs(1),
        has_tests: false,
        test_only: false,
    }
}

fn domains(rows: &[(&str, &[&str])]) -> BTreeMap<String, Vec<String>> {
    rows.iter()
        .map(|(domain, categories)| {
            (
                (*domain).to_owned(),
                categories.iter().map(|item| (*item).to_owned()).collect(),
            )
        })
        .collect()
}

/// Six cases over three domains: numerics (arithmetic, bits), text (regex),
/// control (loop).
fn suite() -> (Vec<Case>, DomainTable) {
    let table = DomainTable::from_manifest(domains(&[
        ("numerics", &["arithmetic", "bits"]),
        ("text", &["regex"]),
        ("control", &["loop"]),
    ]))
    .expect("valid table")
    .expect("table present");
    let mut cases = vec![
        case("a/add", Some("arithmetic")),
        case("a/mul", Some("arithmetic")),
        case("b/shift", Some("bits")),
        case("r/match", Some("regex")),
        case("l/each", Some("loop")),
        case("l/while", Some("loop")),
    ];
    DomainTable::tag_cases(Some(&table), &mut cases).expect("tags valid");
    (cases, table)
}

fn ids(cases: &[Case]) -> BTreeSet<&str> {
    cases.iter().map(|case| case.id.as_str()).collect()
}

fn selectors(
    domains: &[&str],
    categories: &[&str],
    cases: &[&str],
    filter: Option<&str>,
) -> Selectors {
    let owned = |items: &[&str]| items.iter().map(|item| (*item).to_owned()).collect();
    Selectors {
        domains: owned(domains),
        categories: owned(categories),
        cases: owned(cases),
        filter: filter.map(str::to_owned),
    }
}

fn run(sel: &Selectors) -> Result<BTreeSet<String>, SelectionError> {
    let (cases, table) = suite();
    select(cases, Some(&table), sel)
        .map(|picked| picked.iter().map(|case| case.id.clone()).collect())
}

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

#[test]
fn corpus_selection_without_selectors_keeps_every_case() {
    let (cases, table) = suite();
    let total = ids(&cases).len();
    let picked = select(cases, Some(&table), &Selectors::default())
        .ok()
        .expect("all");
    assert_eq!(ids(&picked).len(), total);
}

#[test]
fn corpus_selection_domain_selects_the_cases_of_its_categories() {
    assert_eq!(
        run(&selectors(&["numerics"], &[], &[], None)).ok(),
        Some(set(&["a/add", "a/mul", "b/shift"]))
    );
}

#[test]
fn corpus_selection_category_and_case_lists_add_up() {
    assert_eq!(
        run(&selectors(&[], &["regex", "bits"], &["l/each"], None)).ok(),
        Some(set(&["r/match", "b/shift", "l/each"]))
    );
}

#[test]
fn corpus_selection_filter_unions_with_the_other_selectors() {
    assert_eq!(
        run(&selectors(&["text"], &[], &["a/add"], Some("l/"))).ok(),
        Some(set(&["r/match", "a/add", "l/each", "l/while"]))
    );
}

#[test]
fn corpus_selection_overlapping_selectors_do_not_narrow() {
    assert_eq!(
        run(&selectors(&["numerics"], &["arithmetic"], &["a/add"], None)).ok(),
        Some(set(&["a/add", "a/mul", "b/shift"]))
    );
}

#[test]
fn corpus_selection_every_domain_selects_the_whole_suite() {
    let (cases, table) = suite();
    let all: BTreeSet<String> = cases.iter().map(|case| case.id.clone()).collect();
    let every = selectors(&["numerics", "text", "control"], &[], &[], None);
    assert_eq!(run(&every).ok(), Some(all));
    drop(table);
}

#[test]
fn corpus_selection_unknown_case_domain_or_category_is_a_usage_error() {
    for sel in [
        selectors(&[], &[], &["a/add", "nope"], None),
        selectors(&["nope"], &[], &[], None),
        selectors(&[], &["nope"], &[], None),
    ] {
        assert!(matches!(run(&sel), Err(SelectionError::Usage(_))));
    }
}

#[test]
fn corpus_selection_filter_matching_nothing_alone_is_empty() {
    assert!(matches!(
        run(&selectors(&[], &[], &[], Some("zzz"))),
        Err(SelectionError::Empty(_))
    ));
}

#[test]
fn corpus_selection_domain_selectors_need_a_domain_table() {
    let cases = vec![case("a/add", None), case("a/mul", None)];
    assert!(matches!(
        select(cases, None, &selectors(&["numerics"], &[], &[], None)),
        Err(SelectionError::Usage(_))
    ));
    let cases = vec![case("a/add", None), case("a/mul", None)];
    let picked = select(cases, None, &selectors(&[], &[], &["a/mul"], Some("add")))
        .ok()
        .expect("case and filter work without a table");
    assert_eq!(ids(&picked), BTreeSet::from(["a/add", "a/mul"]));
}

#[test]
fn corpus_selection_table_rejects_a_category_in_two_domains() {
    assert!(DomainTable::from_manifest(domains(&[("x", &["c"]), ("y", &["c"])])).is_err());
    assert!(DomainTable::from_manifest(domains(&[("x", &[])])).is_err());
    assert!(matches!(
        DomainTable::from_manifest(BTreeMap::new()),
        Ok(None)
    ));
}

#[test]
fn corpus_selection_tags_are_checked_against_the_table() {
    let table = DomainTable::from_manifest(domains(&[("x", &["c"])]))
        .expect("valid")
        .expect("present");
    assert!(DomainTable::tag_cases(Some(&table), &mut [case("u", None)]).is_err());
    assert!(DomainTable::tag_cases(Some(&table), &mut [case("u", Some("other"))]).is_err());
    let mut wrong_domain = case("u", Some("c"));
    wrong_domain.domain = Some("y".to_owned());
    assert!(DomainTable::tag_cases(Some(&table), &mut [wrong_domain]).is_err());
    assert!(DomainTable::tag_cases(None, &mut [case("u", Some("c"))]).is_err());
}

/// The committed suites: running every domain selects exactly the suite, and a
/// category selector selects exactly the cases tagged with it.
#[test]
fn corpus_selection_every_domain_of_a_committed_suite_selects_the_suite() {
    // Every corpus suite that declares domains in the public cut.
    fn every_domain_selects_the_suite(name: &str) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus")
            .join(name);
        let loaded = load_suite(&root, "interpreter").unwrap_or_else(|message| panic!("{message}"));
        let table = loaded.domains.expect("committed suite defines domains");
        let all: BTreeSet<String> = loaded.cases.iter().map(|case| case.id.clone()).collect();
        assert!(!all.is_empty());
        let every = Selectors {
            domains: table.domain_names(),
            ..Selectors::default()
        };
        let picked = select(loaded.cases, Some(&table), &every)
            .ok()
            .expect("selection");
        let picked: BTreeSet<String> = picked.iter().map(|case| case.id.clone()).collect();
        assert_eq!(picked, all, "suite {name}");
    }
    for name in ["reference", "product"] {
        every_domain_selects_the_suite(name);
    }
}

#[test]
fn a_gpu_device_is_refused_on_every_target_but_clif_jit() {
    // A device the run's target would ignore must stop the run, so a CPU check never reads as a
    // device verification: rust, canonical, gpu and suite-recipe targets all refuse it.
    for target in ["rust", "canonical", "gpu", "ts", "interpreter"] {
        let message = device_misuse("metal", target).expect("refused");
        assert!(message.contains(target), "{message}");
    }
    assert_eq!(device_misuse("metal", "clif-jit"), None);
    assert_eq!(device_misuse("cuda", "clif-jit"), None);
    assert_eq!(device_misuse("cpu", "rust"), None);
}

#[test]
fn target_accepts_overrides_shared_diagnostics_without_leaking() {
    let make_spec = |targets: BTreeMap<String, TargetExpectation>| super::CaseSpec {
        id: "reject/probe.fab".to_owned(),
        input: PathBuf::from("reject/probe.fab"),
        dir: PathBuf::from("reject"),
        rooted: false,
        single_file: true,
        group: None,
        category: None,
        domain: None,
        args: Vec::new(),
        expect: None,
        targets,
        diagnostics: vec!["E1069".to_owned()],
        bound_target: None,
        needs_device_only: false,
        frontmatter_category: None,
        sections: super::fixture::InputSections::default(),
    };

    let mut faber_accepts = TargetExpectation::pass();
    faber_accepts.accepts = true;
    let targets = BTreeMap::from([("faber".to_owned(), faber_accepts)]);

    let faber = super::resolve_case(make_spec(targets.clone()), "faber", &BTreeMap::new(), None)
        .expect("faber accepts resolves");
    assert!(matches!(faber.target.outcome, Outcome::Pass));
    assert!(!faber.target.rejects);
    assert!(faber.target.reject_tokens.is_empty());

    for other in ["clif-jit", "rust", "roundtrip"] {
        let resolved =
            super::resolve_case(make_spec(targets.clone()), other, &BTreeMap::new(), None)
                .unwrap_or_else(|error| panic!("{other}: resolves: {error}"));
        assert!(
            matches!(resolved.target.outcome, Outcome::Rejects),
            "{other}: must keep rejecting"
        );
        assert!(resolved.target.rejects, "{other}: rejects flag");
        assert_eq!(
            resolved.target.reject_tokens,
            ["E1069"],
            "{other}: keeps shared diagnostics"
        );
    }

    let mut conflict = TargetExpectation::pass();
    conflict.accepts = true;
    conflict.rejects = true;
    conflict.reject_tokens = vec!["E1069".to_owned()];
    let error = super::resolve_case(
        make_spec(BTreeMap::from([("faber".to_owned(), conflict)])),
        "rust",
        &BTreeMap::new(),
        None,
    )
    .err()
    .expect("accepts + diagnostics must fail even for another selected target");
    assert!(
        error.contains("accepts conflicts with diagnostics"),
        "{error}"
    );

    let mut interpreter_accepts = TargetExpectation::pass();
    interpreter_accepts.accepts = true;
    let clif = super::resolve_case(
        make_spec(BTreeMap::from([(
            "interpreter".to_owned(),
            interpreter_accepts,
        )])),
        "clif-jit",
        &BTreeMap::new(),
        None,
    )
    .expect("clif-jit resolves without inheriting interpreter accepts");
    assert!(matches!(clif.target.outcome, Outcome::Rejects));
    assert!(clif.target.rejects);
    assert!(!clif.target.accepts);
    assert_eq!(clif.target.reject_tokens, ["E1069"]);
}
