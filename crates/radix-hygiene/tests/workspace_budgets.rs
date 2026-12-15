//! Workspace-wide hygiene policy checks: every member's `hygiene.toml` is read
//! and enforced together, so a missing or malformed policy cannot pass.

use radix_hygiene::{MemberHygiene, check_workspace_budgets, parse_member_hygiene};
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    radix_hygiene::workspace_root().expect("locate the workspace for the ratchet")
}

#[test]
fn every_workspace_member_is_within_its_budgets() {
    let violations = check_workspace_budgets(&workspace_root());
    assert!(
        violations.is_empty(),
        "workspace hygiene policy violations:\n{}",
        violations.join("\n")
    );
}

fn fixture(name: &str, members: &[&str]) -> PathBuf {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("radix-hygiene-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create fixture workspace");
    let list = members
        .iter()
        .map(|member| format!("    \"{member}\",\n"))
        .collect::<String>();
    fs::write(
        root.join("Cargo.toml"),
        format!("[workspace]\nmembers = [\n{list}]\n"),
    )
    .expect("write workspace manifest");
    for member in members {
        let dir = root.join(member);
        fs::create_dir_all(dir.join("src")).expect("create member source root");
        let package = member.rsplit('/').next().expect("member path has a name");
        fs::write(
            dir.join("Cargo.toml"),
            format!("[package]\nname = \"{package}\"\n"),
        )
        .expect("write member manifest");
    }
    root
}

fn policy() -> String {
    "subtract_self_expect = false\n\
     companion_convention = false\n\
     exclude_path_suffixes = []\n\
     \n\
     [budgets]\n\
     unwrap = 0\n\
     expect = 0\n\
     panic = 0\n\
     unreachable = 0\n\
     todo = 0\n\
     unimplemented = 0\n\
     let_underscore = 0\n\
     inline_test_modules = 0\n\
     test_attr_in_production = 0\n"
        .to_owned()
}

fn write_file(root: &Path, relative: &str, contents: &str) {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fixture parent");
    }
    fs::write(path, contents).expect("write fixture file");
}

#[test]
fn over_budget_unwrap_names_the_member() {
    let root = fixture("over-budget", &["fixture-a"]);
    write_file(&root, "fixture-a/hygiene.toml", &policy());
    write_file(
        &root,
        "fixture-a/src/lib.rs",
        "fn probe() { value.unwrap(); }\n",
    );

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.iter().any(|violation| {
            violation.contains("fixture-a")
                && violation.contains(".unwrap() budget exceeded: found 1, max 0.")
        }),
        "expected the over-budget unwrap to name the member: {violations:?}"
    );
}

#[test]
fn missing_policy_file_is_a_violation() {
    let root = fixture("missing-policy", &["fixture-a"]);
    write_file(&root, "fixture-a/src/lib.rs", "fn probe() {}\n");

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.iter().any(|violation| {
            violation.contains("fixture-a") && violation.contains("hygiene.toml")
        }),
        "expected a missing policy to name the member and path: {violations:?}"
    );
}

#[test]
fn unknown_key_is_a_violation() {
    let root = fixture("unknown-key", &["fixture-a"]);
    let text = format!("{}unknown_key = 1\n", policy());
    write_file(&root, "fixture-a/hygiene.toml", &text);
    write_file(&root, "fixture-a/src/lib.rs", "fn probe() {}\n");

    let violations = check_workspace_budgets(&root);

    assert!(
        violations
            .iter()
            .any(|violation| violation.contains("fixture-a") && violation.contains("unknown_key")),
        "expected an unknown key to name the member and key: {violations:?}"
    );
}

#[test]
fn missing_budget_key_is_a_violation() {
    let root = fixture("missing-budget-key", &["fixture-a"]);
    let text = policy().replace("panic = 0\n", "");
    write_file(&root, "fixture-a/hygiene.toml", &text);
    write_file(&root, "fixture-a/src/lib.rs", "fn probe() {}\n");

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.iter().any(|violation| {
            violation.contains("fixture-a") && violation.contains("budgets.panic")
        }),
        "expected a missing budget key to name the member and key: {violations:?}"
    );
}

#[test]
fn non_integer_budget_value_is_a_violation() {
    let root = fixture("non-integer", &["fixture-a"]);
    let text = policy().replace("unwrap = 0\n", "unwrap = nope\n");
    write_file(&root, "fixture-a/hygiene.toml", &text);
    write_file(&root, "fixture-a/src/lib.rs", "fn probe() {}\n");

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.iter().any(|violation| {
            violation.contains("fixture-a") && violation.contains("budgets.unwrap")
        }),
        "expected a non-integer value to name the member and key: {violations:?}"
    );
}

#[test]
fn duplicate_key_is_a_violation() {
    let root = fixture("duplicate-key", &["fixture-a"]);
    let text = format!("{}unwrap = 0\n", policy());
    write_file(&root, "fixture-a/hygiene.toml", &text);
    write_file(&root, "fixture-a/src/lib.rs", "fn probe() {}\n");

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.iter().any(|violation| {
            violation.contains("fixture-a") && violation.contains("duplicate key budgets.unwrap")
        }),
        "expected a duplicate key to name the member and key: {violations:?}"
    );
}

#[test]
fn harness_component_splits_the_scan() {
    let root = fixture("harness-split", &["fixture-a"]);
    let text = format!(
        "{}[harness]\ncomponent = \"exempla_e2e\"\n\n[harness.budgets]\nunwrap = 0\n\
         expect = 0\npanic = 0\nunreachable = 0\ntodo = 0\nunimplemented = 0\n\
         let_underscore = 0\ninline_test_modules = 0\ntest_attr_in_production = 0\n",
        policy()
    );
    write_file(&root, "fixture-a/hygiene.toml", &text);
    write_file(&root, "fixture-a/src/paths.rs", "fn probe() {}\n");
    write_file(
        &root,
        "fixture-a/src/exempla_e2e/case.rs",
        "fn harness() { value.unwrap(); }\n",
    );

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.iter().any(|violation| {
            violation.contains("fixture-a (harness):")
                && violation.contains(".unwrap() budget exceeded: found 1, max 0.")
        }),
        "expected the harness scope to report its own unwrap: {violations:?}"
    );
    assert!(
        !violations
            .iter()
            .any(|violation| violation.starts_with("fixture-a:")),
        "production must not absorb the harness file: {violations:?}"
    );
}

#[test]
fn subtract_self_expect_discounts_self_expect() {
    let root = fixture("subtract-self-expect", &["fixture-a"]);
    write_file(
        &root,
        "fixture-a/hygiene.toml",
        &policy().replace(
            "subtract_self_expect = false",
            "subtract_self_expect = true",
        ),
    );
    write_file(
        &root,
        "fixture-a/src/lib.rs",
        "fn probe() { self.expect(\"parser\"); }\n",
    );

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.is_empty(),
        "subtract_self_expect should discount the parser expect: {violations:?}"
    );
}

#[test]
fn empty_src_is_a_violation() {
    let root = fixture("empty-src", &["fixture-a"]);
    write_file(&root, "fixture-a/hygiene.toml", &policy());

    let violations = check_workspace_budgets(&root);

    assert!(
        violations.iter().any(|violation| {
            violation.contains("fixture-a") && violation.contains("production scan is empty")
        }),
        "expected an empty source scan to name the member: {violations:?}"
    );
}

#[test]
fn parse_member_hygiene_accepts_the_full_schema() {
    let text = "subtract_self_expect = true\n\
                companion_convention = true\n\
                exclude_path_suffixes = [\"support.rs\"]\n\
                must_cover = [\"paths.rs\"]\n\
                \n\
                [budgets]\n\
                unwrap = 0\n\
                expect = 1\n\
                panic = 2\n\
                unreachable = 3\n\
                todo = 4\n\
                unimplemented = 5\n\
                let_underscore = 6\n\
                inline_test_modules = 7\n\
                test_attr_in_production = 8\n\
                \n\
                [harness]\n\
                component = \"exempla_e2e\"\n\
                must_cover = [\"case.rs\"]\n\
                \n\
                [harness.budgets]\n\
                unwrap = 9\n\
                expect = 10\n\
                panic = 11\n\
                unreachable = 12\n\
                todo = 13\n\
                unimplemented = 14\n\
                let_underscore = 15\n\
                inline_test_modules = 16\n\
                test_attr_in_production = 17\n";

    let parsed: MemberHygiene = parse_member_hygiene(text).expect("full schema parses");

    assert!(parsed.subtract_self_expect);
    assert!(parsed.companion_convention);
    assert_eq!(parsed.exclude_path_suffixes, ["support.rs"]);
    assert_eq!(parsed.must_cover, ["paths.rs"]);
    assert_eq!(parsed.budgets.test_attr_in_production, 8);
    let harness = parsed.harness.expect("harness table parses");
    assert_eq!(harness.component, "exempla_e2e");
    assert_eq!(harness.must_cover, ["case.rs"]);
    assert_eq!(harness.budgets.inline_test_modules, 16);
}

/// A stale branch can restore a deleted printer without restoring its workspace
/// membership. Cargo's member checks cannot see those orphaned crates.
#[test]
fn retired_external_emitter_crates_stay_out_of_the_tree() {
    let crates = workspace_root().join("crates");
    for printer in [
        "radix-air-stablehlo",
        "radix-mir-sexp",
        "radix-hir-c",
        "radix-hir-ts",
        "radix-hir-go",
        "radix-hir-swift",
        "radix-hir-python",
        "radix-mir-python",
    ] {
        let dir = crates.join(printer);
        for source in ["Cargo.toml", "src/lib.rs"] {
            let path = dir.join(source);
            assert!(
                !path.try_exists().expect("check retired emitter path"),
                "retired emitter restored at {}",
                path.display()
            );
        }
    }
    let emitters = workspace_root().join("emitters");
    for emitter in ["faber-emit-amd", "faber-emit-cuda", "faber-emit-metal"] {
        let dir = emitters.join(emitter);
        for source in ["Cargo.toml", "src/lib.rs"] {
            let path = dir.join(source);
            assert!(
                !path.try_exists().expect("check retired emitter path"),
                "retired emitter restored at {}",
                path.display()
            );
        }
    }
}
