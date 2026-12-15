//! Subprocess checks for `faber check --complexity-budget`.
//!
//! Identity assertions target the rendered label
//! `W0046` (complexity budget exceeded), never
//! free-form prose. Warn-count differentials prove the budget value reached
//! the pass: `branchy` scores 13 and `steady` scores 12 (base 1 plus one
//! decision point per standalone `si`), so the pair pins the baked default
//! (12) and both override directions.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const WARN_LABEL: &str = "W0046";

/// `branchy` = 12 standalone `si` branches (score 13, over the baked default
/// 12); `steady` = 11 branches (score 12, exactly at it). Identifiers avoid
/// pack keyword near-misses so LOCALE002 suggestions stay out of the counts.
const MAIN_FAB: &str = r#"+++
locale = "en"
+++

fn branchy(int seed) → int {
    mut _ n ← 0
    if seed ≡ 1 { n ← 1 }
    if seed ≡ 2 { n ← 2 }
    if seed ≡ 3 { n ← 3 }
    if seed ≡ 4 { n ← 4 }
    if seed ≡ 5 { n ← 5 }
    if seed ≡ 6 { n ← 6 }
    if seed ≡ 7 { n ← 7 }
    if seed ≡ 8 { n ← 8 }
    if seed ≡ 9 { n ← 9 }
    if seed ≡ 10 { n ← 10 }
    if seed ≡ 11 { n ← 11 }
    if seed ≡ 12 { n ← 12 }
    return n
}

fn steady(int seed) → int {
    mut _ n ← 0
    if seed ≡ 1 { n ← 1 }
    if seed ≡ 2 { n ← 2 }
    if seed ≡ 3 { n ← 3 }
    if seed ≡ 4 { n ← 4 }
    if seed ≡ 5 { n ← 5 }
    if seed ≡ 6 { n ← 6 }
    if seed ≡ 7 { n ← 7 }
    if seed ≡ 8 { n ← 8 }
    if seed ≡ 9 { n ← 9 }
    if seed ≡ 10 { n ← 10 }
    if seed ≡ 11 { n ← 11 }
    return n
}

main {
    let _ loud ← branchy(3)
    let _ hushed ← steady(4)
    print "probe"
}
"#;

fn budget_fixture_package(label: &str) -> TempDir {
    let package = TempDir::new("faber-complexity-budget", label);
    let src = package.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "complexity-budget-check"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(src.join("main.fab"), MAIN_FAB).expect("write entry");
    package
}

fn run_faber_check(args: &[&str], package: &Path) -> (String, String, Option<i32>) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.args(args).arg(package);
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

fn warn_count(stderr: &str) -> usize {
    stderr.matches(WARN_LABEL).count()
}

#[test]
fn check_complexity_budget_baked_default_applies_without_flag() {
    let package = budget_fixture_package("default");
    let (_, stderr, code) = run_faber_check(&["check"], &package);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    // Baked default 12: branchy (13) warns, steady (12) stays silent.
    assert_eq!(warn_count(&stderr), 1, "stderr:\n{stderr}");
}

#[test]
fn check_complexity_budget_warns_at_budget_n() {
    let package = budget_fixture_package("warn");
    let (_, stderr, code) = run_faber_check(&["check", "--complexity-budget", "5"], &package);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    // Budget 5: both branchy (13) and steady (12) exceed it.
    assert_eq!(warn_count(&stderr), 2, "stderr:\n{stderr}");
}

#[test]
fn check_complexity_budget_silent_at_higher_budget() {
    let package = budget_fixture_package("silent");
    let (_, stderr, code) = run_faber_check(&["check", "--complexity-budget", "13"], &package);
    assert_eq!(code, Some(0), "check must stay green:\n{stderr}");
    // Budget 13: branchy (13) is at the budget, steady (12) under it.
    assert_eq!(warn_count(&stderr), 0, "stderr:\n{stderr}");
}

#[test]
fn check_complexity_budget_invalid_values_fail_with_clap_standard_error() {
    let package = budget_fixture_package("invalid");
    for invalid in ["0", "abc"] {
        let (_, stderr, code) =
            run_faber_check(&["check", "--complexity-budget", invalid], &package);
        assert_ne!(code, Some(0), "budget {invalid} must be rejected");
        assert_eq!(
            code,
            Some(64),
            "clap usage error exit for {invalid}:\n{stderr}"
        );
        assert!(
            stderr.contains("invalid value") && stderr.contains("--complexity-budget"),
            "clap standard error text expected for {invalid}:\n{stderr}"
        );
    }
}

/// One standalone `if` per function: score 2 (base 1 plus one decision point).
const STDIN_FAB: &str = r#"+++
locale = "en"
+++

fn tick(int seed) → int {
    if seed ≡ 1 { return 1 }
    return seed
}

main {
    let _ n ← tick(0)
}
"#;

/// Kernel score 2 (base 1 plus its region `for`) and host score 2 (base 1 plus one
/// `if`), so each budget can be shown to leave the other layer's function alone.
const STDIN_KERNEL_FAB: &str = r#"+++
locale = "en"
+++

@ kernel
@ public
fn bump<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> t, i32 step) → void {
    for from dom at [i] thread lane let v {
        t[[i]] ← v + (step ↦ f32)
    }
}

fn host_helper(int x) → int {
    if x ≡ 1 { return 2 }
    return x + 1
}

main {
    let size N ← 4
    mut tensor<f32, [size N]> t ← tf32[size N] {}
    let tensor<f32, [size N]> z ← tf32[size N] {}

    do device {
        bump(z, mut t, 1)
    }
    let _ y ← host_helper(2)
}
"#;

fn run_faber_check_stdin(args: &[&str], source: &str) -> (String, String, Option<i32>) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command
        .args(args)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn faber check");
    std::io::Write::write_all(&mut child.stdin.take().expect("stdin"), source.as_bytes())
        .expect("write stdin source");
    let output = child.wait_with_output().expect("faber check exits");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
    )
}

#[test]
fn check_complexity_budget_overrides_the_stdin_route() {
    let (_, stderr, code) =
        run_faber_check_stdin(&["check", "--complexity-budget", "1"], STDIN_FAB);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        1,
        "budget 1 warns on a score-2 function:\n{stderr}"
    );
    assert!(
        stderr.contains("budget 1") || stderr.contains("budget = 1"),
        "reported budget must be the override:\n{stderr}"
    );

    let (_, stderr, code) =
        run_faber_check_stdin(&["check", "--complexity-budget", "2"], STDIN_FAB);
    assert_eq!(code, Some(0), "check must stay green:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        0,
        "budget 2 silences a score-2 function:\n{stderr}"
    );
}

#[test]
fn check_kernel_complexity_budget_is_independent_on_the_stdin_route() {
    // The kernel's own flag decides its outcome and leaves the score-2 host silent.
    let (_, stderr, code) = run_faber_check_stdin(
        &["check", "--kernel-complexity-budget", "1"],
        STDIN_KERNEL_FAB,
    );
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        1,
        "kernel budget 1 warns on the score-2 kernel only:\n{stderr}"
    );
    assert!(
        stderr.contains("`bump`") && !stderr.contains("`host_helper`"),
        "the kernel budget reached only the kernel:\n{stderr}"
    );
    let (_, stderr, code) = run_faber_check_stdin(
        &["check", "--kernel-complexity-budget", "2"],
        STDIN_KERNEL_FAB,
    );
    assert_eq!(code, Some(0), "check must stay green:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        0,
        "kernel budget 2 silences the kernel:\n{stderr}"
    );

    // The ordinary budget decides the host outcome and leaves the kernel silent.
    let (_, stderr, code) =
        run_faber_check_stdin(&["check", "--complexity-budget", "1"], STDIN_KERNEL_FAB);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        1,
        "ordinary budget 1 warns on the score-2 host only:\n{stderr}"
    );
    assert!(
        stderr.contains("`host_helper`") && !stderr.contains("`bump`"),
        "the ordinary budget reached only the host function:\n{stderr}"
    );

    // Both layers at 1 warn once per over-budget function.
    let (_, stderr, code) = run_faber_check_stdin(
        &[
            "check",
            "--kernel-complexity-budget",
            "1",
            "--complexity-budget",
            "1",
        ],
        STDIN_KERNEL_FAB,
    );
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        2,
        "both budgets warn their own function:\n{stderr}"
    );
}
