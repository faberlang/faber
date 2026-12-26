//! Subprocess CLI checks for `W0073` (`PreferMembership`) warning spans,
//! suggested replacements, and target/policy interactions.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const WARN_LABEL: &str = "W0073";

const BODY_WITH_CHAINS: &str = r#"fn parse_flag(string s) → signed {
    if s ≡ "true" or s ≡ "1" then return 1
    return 0
}

fn is_terminal(string stage) → bool {
    if stage ≢ "ready" and stage ≢ "claimed" and stage ≢ "review" then return false
    return true
}

fn should_check(bool enabled, string kind) → bool {
    if enabled and (kind ≡ "review" or kind ≡ "audit") then return true
    return false
}

main {
    if parse_flag("1") ≡ 1 and is_terminal("done") and should_check(true, "audit") {
        let _ ok ← 1
        let _ used ← ok
        assert used ≡ 1
    }
}
"#;

const BODY_REWRITTEN: &str = r#"fn parse_flag(string s) → signed {
    if s ∈ ["true", "1"] then return 1
    return 0
}

fn is_terminal(string stage) → bool {
    if stage ∉ ["ready", "claimed", "review"] then return false
    return true
}

fn should_check(bool enabled, string kind) → bool {
    if enabled and kind ∈ ["review", "audit"] then return true
    return false
}

main {
    if parse_flag("1") ≡ 1 and is_terminal("done") and should_check(true, "audit") {
        let _ ok ← 1
        let _ used ← ok
        assert used ≡ 1
    }
}
"#;

fn fixture_file(label: &str, body: &str) -> (TempDir, std::path::PathBuf) {
    let dir = TempDir::new("faber-prefer-membership", label);
    let file = dir.join("check.fab");
    let full = format!("+++\nlocale = \"en\"\n+++\n{body}");
    fs::write(&file, full).expect("write fixture file");
    (dir, file)
}

fn run_faber_check(args: &[&str], target: &Path) -> (String, String, Option<i32>) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    command.args(args).arg(target);
    let output = command
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber check");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
    )
}

fn byte_span_in(body: &str, needle: &str) -> String {
    let start = body.find(needle).expect("needle present in body");
    let end = start + needle.len();
    format!("{start}..{end}")
}

#[test]
fn check_prefer_membership_reports_exact_spans_and_suggestions() {
    let (_dir, file) = fixture_file("chains", BODY_WITH_CHAINS);
    let (_, stderr, code) = run_faber_check(&["check"], &file);
    assert_eq!(code, Some(0), "warn-only W0073 must exit 0:\n{stderr}");
    let bracketed = format!("[{WARN_LABEL}]");
    assert_eq!(
        stderr.matches(&bracketed).count(),
        3,
        "expected exactly three W0073 warnings:\n{stderr}"
    );

    let positive_span = byte_span_in(BODY_WITH_CHAINS, r#"s ≡ "true" or s ≡ "1""#);
    let negative_span = byte_span_in(
        BODY_WITH_CHAINS,
        r#"stage ≢ "ready" and stage ≢ "claimed" and stage ≢ "review""#,
    );
    let nested_span = byte_span_in(BODY_WITH_CHAINS, r#"(kind ≡ "review" or kind ≡ "audit")"#);

    assert!(
        stderr.contains(&format!(
            r#"fix (machine-applicable): {positive_span} => `s ∈ ["true", "1"]`"#
        )),
        "expected positive chain span {positive_span} and suggestion in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            r#"fix (machine-applicable): {negative_span} => `stage ∉ ["ready", "claimed", "review"]`"#
        )),
        "expected negative chain span {negative_span} and suggestion in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            r#"fix (machine-applicable): {nested_span} => `kind ∈ ["review", "audit"]`"#
        )),
        "expected nested chain span {nested_span} and suggestion in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("span: {positive_span}")),
        "expected positive span header:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("span: {negative_span}")),
        "expected negative span header:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("span: {nested_span}")),
        "expected nested span header:\n{stderr}"
    );
}

#[test]
fn check_prefer_membership_rewritten_file_is_clean_and_target_policy_applies() {
    let bracketed = format!("[{WARN_LABEL}]");
    let (_clean_dir, clean_file) = fixture_file("rewritten", BODY_REWRITTEN);
    let (_, clean_stderr, clean_code) = run_faber_check(&["check"], &clean_file);
    assert_eq!(
        clean_code,
        Some(0),
        "rewritten file must check clean:\n{clean_stderr}"
    );
    assert_eq!(
        clean_stderr.matches(&bracketed).count(),
        0,
        "rewritten file must emit zero W0073 warnings:\n{clean_stderr}"
    );

    let (_dir, file) = fixture_file("policy", BODY_WITH_CHAINS);
    let (_, denied_stderr, denied_code) = run_faber_check(&["check", "--deny", WARN_LABEL], &file);
    assert_ne!(
        denied_code,
        Some(0),
        "--deny W0073 must promote warnings to failure:\n{denied_stderr}"
    );
    assert_eq!(
        denied_stderr.matches(&bracketed).count(),
        3,
        "denied run still reports all three W0073 sites:\n{denied_stderr}"
    );

    let (_, allowed_stderr, allowed_code) =
        run_faber_check(&["check", "--allow", WARN_LABEL], &file);
    assert_eq!(
        allowed_code,
        Some(0),
        "--allow W0073 must succeed:\n{allowed_stderr}"
    );
    assert_eq!(
        allowed_stderr.matches(&bracketed).count(),
        0,
        "--allow W0073 must suppress W0073:\n{allowed_stderr}"
    );

    let (_, clif_stderr, clif_code) = run_faber_check(&["check", "--target", "clif"], &file);
    assert_eq!(
        clif_code,
        Some(0),
        "clif check must succeed:\n{clif_stderr}"
    );
    assert_eq!(
        clif_stderr.matches(&bracketed).count(),
        3,
        "clif target supports collection membership and reports all three W0073 sites:\n{clif_stderr}"
    );

    // Keep W0073 independent of the formatter: `faber format` does not rewrite
    // repeated comparisons into `∈`/`∉`.
    let (format_stdout, format_stderr, format_code) = run_faber_check(&["format"], &file);
    assert!(
        format_code == Some(0) || format_code == Some(1),
        "faber format must run cleanly:\nstdout:\n{format_stdout}\nstderr:\n{format_stderr}"
    );
    let on_disk = fs::read_to_string(&file).expect("read fixture after report-only format");
    assert!(
        on_disk.contains(r#"s ≡ "true" or s ≡ "1""#),
        "formatter must leave repeated comparisons untouched:\n{on_disk}"
    );
}
