//! Subprocess checks for `faber check --complexity-budget`.
//!
//! Identity assertions target the rendered label
//! `W0046` (complexity budget exceeded), never
//! free-form prose. Warn-count differentials prove the budget value reached
//! the pass: `branchy` scores 13 and `steady` scores 12 (one point per
//! standalone assigning `if`), so the pair pins the baked default
//! (12) and both override directions. A second fixture pins that the
//! cognitive score is unchanged by `faber format --canonical` /
//! `--common` / `--compact`.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const WARN_LABEL: &str = "W0046";

/// `branchy` = 13 standalone assigning `if` branches (score 13, over the baked
/// default 12); `steady` = 12 branches (score 12, exactly at it). Identifiers
/// avoid accent variants of pack keywords so LOCALE002 suggestions stay out of the counts.
const MAIN_FAB: &str = r#"+++
locale = "en"
+++

fn branchy(signed seed) → signed {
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
    if seed ≡ 13 { n ← 13 }
    return n
}

fn steady(signed seed) → signed {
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
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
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
fn check_complexity_budget_zero_disables_w0046() {
    let package = budget_fixture_package("zero");
    let (_, stderr, code) = run_faber_check(&["check", "--complexity-budget", "0"], &package);
    assert_eq!(code, Some(0), "check must stay green:\n{stderr}");
    // Budget 0 disables W0046 for regular functions (branchy 13 and steady 12).
    assert_eq!(warn_count(&stderr), 0, "stderr:\n{stderr}");
}

#[test]
fn check_complexity_budget_invalid_values_fail_with_clap_standard_error() {
    let package = budget_fixture_package("invalid");
    let invalid = "abc";
    let (_, stderr, code) = run_faber_check(&["check", "--complexity-budget", invalid], &package);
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

/// Two standalone assigning `if`s: score 2.
const STDIN_FAB: &str = r#"+++
locale = "en"
+++

fn tick(signed seed) → signed {
    mut _ n ← seed
    if seed ≡ 1 { n ← 1 }
    if seed ≡ 2 { n ← 2 }
    return n
}

main {
    let _ n ← tick(0)
}
"#;

/// Kernel score 3 (two assigning `if`s plus the region `for`) and host score 2
/// (two assigning `if`s), so each budget can leave the other layer alone.
const STDIN_KERNEL_FAB: &str = r#"+++
locale = "en"
+++

@ kernel
@ public
fn bump<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> t, i32 step) → void {
    mut f32 n ← 0.0
    if step ≻ 0 { n ← 1.0 }
    if step ≻ 1 { n ← 2.0 }
    for from dom at [i] thread lane let v {
        t[[i]] ← v + n
    }
}

fn host_helper(signed x) → signed {
    mut _ n ← x
    if x ≡ 1 { n ← 2 }
    if x ≡ 2 { n ← 3 }
    return n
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
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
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
        &["check", "--kernel-complexity-budget", "2"],
        STDIN_KERNEL_FAB,
    );
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        1,
        "kernel budget 2 warns on the score-3 kernel only:\n{stderr}"
    );
    assert!(
        stderr.contains("`bump`") && !stderr.contains("`host_helper`"),
        "the kernel budget reached only the kernel:\n{stderr}"
    );
    let (_, stderr, code) = run_faber_check_stdin(
        &["check", "--kernel-complexity-budget", "3"],
        STDIN_KERNEL_FAB,
    );
    assert_eq!(code, Some(0), "check must stay green:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        0,
        "kernel budget 3 silences the kernel:\n{stderr}"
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

    // Both layers at tight budgets warn once per over-budget function.
    let (_, stderr, code) = run_faber_check_stdin(
        &[
            "check",
            "--kernel-complexity-budget",
            "2",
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

    // Zero disables only its own tier.
    let (_, stderr, code) = run_faber_check_stdin(
        &[
            "check",
            "--kernel-complexity-budget",
            "0",
            "--complexity-budget",
            "1",
        ],
        STDIN_KERNEL_FAB,
    );
    assert_eq!(code, Some(0), "check must stay green:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        1,
        "kernel budget 0 disables W0046 on the kernel only:\n{stderr}"
    );
    assert!(
        stderr.contains("`host_helper`") && !stderr.contains("`bump`"),
        "only the host function should warn:\n{stderr}"
    );

    let (_, stderr, code) = run_faber_check_stdin(
        &[
            "check",
            "--kernel-complexity-budget",
            "2",
            "--complexity-budget",
            "0",
        ],
        STDIN_KERNEL_FAB,
    );
    assert_eq!(code, Some(0), "check must stay green:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        1,
        "ordinary budget 0 disables W0046 on the host only:\n{stderr}"
    );
    assert!(
        stderr.contains("`bump`") && !stderr.contains("`host_helper`"),
        "only the kernel function should warn:\n{stderr}"
    );
}

/// Nested control plus zero-cost fallbacks, written so `--canonical` /
/// `--common` / `--compact` can rewrite surface sugar without changing HIR
/// structure the scorer walks.
const FORMAT_STABILITY_FAB: &str = r#"+++
locale = "en"
+++

fn recover(signed ∪ none x) → signed {
    return x ⁇ 0
}

fn nested(list<signed> xs, signed ∪ none seed) → signed {
    mut signed n ← seed ⁇ 0
    for from xs let x {
        if x ≡ 0 then continue
        if x ≻ 0 and x ≺ 10 and n ≺ 100 {
            do {
                n ← n + (x ↦ signed ⊥ 0)
            }
            catch err {
                n ← 0
            }
        }
    }
    return n
}

main {
    let _ a ← recover(1)
    let _ b ← nested([1, 2], 0)
}
"#;

fn format_stability_package(label: &str) -> TempDir {
    let package = TempDir::new("faber-complexity-format", label);
    let src = package.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "complexity-format-stability"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(src.join("main.fab"), FORMAT_STABILITY_FAB).expect("write entry");
    package
}

fn run_faber_format_stdout(path: &Path, style: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["format", "--stdout", style])
        .arg(path)
        .output()
        .expect("spawn faber format");
    assert!(
        output.status.success(),
        "faber format {style} --stdout failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Lowest budget that silences every `W0046` in `package`. Requires at least
/// one considered body with score ≥ 1, which this fixture provides.
fn silencing_budget(package: &Path) -> u32 {
    let mut low = 1_u32;
    let mut high = 64_u32;
    while low < high {
        let mid = low + (high - low) / 2;
        let budget = mid.to_string();
        let (_, stderr, code) =
            run_faber_check(&["check", "--complexity-budget", &budget], package);
        assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
        if warn_count(&stderr) == 0 {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

#[test]
fn cognitive_score_is_stable_across_format_styles() {
    let package = format_stability_package("original");
    let original = silencing_budget(&package);
    assert!(
        original > 1,
        "fixture must score above the recoverable zero-cost fallbacks"
    );

    let (_, stderr, code) = run_faber_check(&["check", "--complexity-budget", "1"], &package);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        1,
        "zero-cost fallbacks must not warn; only the nested function should:\n{stderr}"
    );

    for style in ["--canonical", "--common", "--compact"] {
        let formatted = run_faber_format_stdout(&package.join("src/main.fab"), style);
        let styled = format_stability_package(style.trim_start_matches('-'));
        fs::write(styled.join("src/main.fab"), formatted).expect("write formatted source");
        let scored = silencing_budget(&styled);
        assert_eq!(
            scored, original,
            "cognitive score changed under faber format {style}"
        );
    }
}
