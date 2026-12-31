use super::*;

fn bound_case(target: &str) -> Case {
    let directory = tempfile::tempdir().expect("temp directory");
    let input = directory.path().join("bound.fab");
    fs::write(
        &input,
        format!("+++ toml\n[build]\ntarget = \"{target}\"\n\n+++ faber\nmain {{ }}\n"),
    )
    .expect("write case source");
    single_case(&input, "clif-jit").unwrap_or_else(|error| panic!("load case: {error}"))
}

#[test]
fn clif_bound_reference_cases_are_not_c_cases() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/concept");
    for path in [
        "range-head-sugar-en/invalid-carried-aligned-length.fab",
        "range-head-sugar-en/invalid-dynamic-aligned-empty-later.fab",
        "range-head-sugar-en/invalid-dynamic-aligned-empty.fab",
        "range-head-sugar-en/invalid-dynamic-aligned-full-carrier.fab",
        "range-head-sugar-en/invalid-dynamic-aligned-length.fab",
        "range-head-sugar-la/invalid-dynamic-lockstep-length.fab",
    ] {
        let input = root.join(path);
        let c = single_case(&input, "c").unwrap_or_else(|error| panic!("load C case: {error}"));
        assert!(matches!(c.target.outcome, Outcome::NotApplicable), "{path}");
        let clif = single_case(&input, "clif-jit")
            .unwrap_or_else(|error| panic!("load CLIF case: {error}"));
        assert!(
            !matches!(clif.target.outcome, Outcome::NotApplicable),
            "{path}"
        );
    }
    let product = root.join("range-head-sugar-en/invalid-exact-product-overflow.fab");
    let c = single_case(&product, "c").unwrap_or_else(|error| panic!("load product: {error}"));
    assert!(!matches!(c.target.outcome, Outcome::NotApplicable));
}

#[test]
fn clif_binding_selects_the_jit_lane() {
    let case = bound_case("clif");
    assert!(matches!(case.target.outcome, Outcome::Pass));
}

#[test]
fn source_build_binding_makes_other_corpus_targets_not_applicable() {
    let case = bound_case("python");
    assert!(matches!(case.target.outcome, Outcome::NotApplicable));
    assert_eq!(
        case.target.reason.as_deref(),
        Some("case declares build target `python`, not `clif-jit`")
    );
}

// The equal-length lockstep reduction case carries no source build binding: it
// runs on the CLIF lane and on every admitted source target, and a target
// that cannot walk it refuses by name rather than being scoped out.
#[test]
fn equal_length_lockstep_reduction_case_is_target_neutral() {
    let input = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/implied-range/lockstep-reductions-walk-equal-lengths/main.fab",
    );
    let text = fs::read_to_string(&input).expect("read the lockstep reduction case");
    assert!(
        !text.contains("[build]"),
        "the case must not bind itself to one source target"
    );
    for target in ["clif-jit", "c"] {
        let case = single_case(&input, target)
            .unwrap_or_else(|error| panic!("load {target} case: {error}"));
        assert!(
            matches!(case.target.outcome, Outcome::Pass),
            "{target}: {:?}",
            case.target.reason
        );
    }
}

#[test]
fn source_build_binding_keeps_its_own_target_applicable() {
    let directory = tempfile::tempdir().expect("temp directory");
    let input = directory.path().join("bound.fab");
    fs::write(
        &input,
        "+++ toml\n[build]\ntarget = \"python\"\n\n+++ faber\nmain { }\n",
    )
    .expect("write case source");
    let case = single_case(&input, "python")
        .unwrap_or_else(|error| panic!("load bound-target case: {error}"));
    assert!(matches!(case.target.outcome, Outcome::Pass));
}

#[test]
fn unbound_case_keeps_ordinary_target_applicability() {
    let directory = tempfile::tempdir().expect("temp directory");
    let input = directory.path().join("unbound.fab");
    fs::write(&input, "+++ faber\nmain { }\n").expect("write case source");
    let case = single_case(&input, "clif-jit")
        .unwrap_or_else(|error| panic!("load unbound case: {error}"));
    assert!(matches!(case.target.outcome, Outcome::Pass));
}

#[test]
fn source_frontmatter_target_extraction_requires_a_string() {
    let table: toml::Table = toml::from_str("build = { target = 3 }").expect("valid TOML");
    assert_eq!(frontmatter_build_target(&table), None);
}

#[test]
fn source_frontmatter_target_extraction_reads_build_target() {
    let table: toml::Table = toml::from_str("build = { target = \"python\" }").expect("valid TOML");
    assert_eq!(frontmatter_build_target(&table).as_deref(), Some("python"));
}

#[test]
fn unknown_build_target_does_not_make_a_case_not_applicable() {
    let directory = tempfile::tempdir().expect("temp directory");
    let input = directory.path().join("unknown.fab");
    fs::write(
        &input,
        "+++ toml\n[build]\ntarget = \"not-a-target\"\n\n+++ faber\nmain { }\n",
    )
    .expect("write case source");
    let case = single_case(&input, "clif-jit")
        .unwrap_or_else(|error| panic!("load unknown-target case: {error}"));
    assert!(matches!(case.target.outcome, Outcome::Pass));
}

#[test]
fn non_six_source_build_target_binding_scopes_accurately() {
    let case = bound_case("odin");
    assert!(matches!(case.target.outcome, Outcome::NotApplicable));
    assert_eq!(
        case.target.reason.as_deref(),
        Some("case declares build target `odin`, not `clif-jit`")
    );

    let directory = tempfile::tempdir().expect("temp directory");
    let input = directory.path().join("bound-odin.fab");
    fs::write(
        &input,
        "+++ toml\n[build]\ntarget = \"odin\"\n\n+++ faber\nmain { }\n",
    )
    .expect("write case source");
    let odin = single_case(&input, "odin").unwrap_or_else(|error| panic!("load odin: {error}"));
    assert!(matches!(odin.target.outcome, Outcome::Pass));
    let llvm = single_case(&input, "llvm").unwrap_or_else(|error| panic!("load llvm: {error}"));
    assert!(matches!(llvm.target.outcome, Outcome::NotApplicable));
    assert_eq!(
        corpus_binding_target("wgsl-text"),
        corpus_binding_target("wgsl")
    );
}
