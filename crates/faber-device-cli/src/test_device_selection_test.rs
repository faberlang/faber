//! Device admission follows selected case roots, including calls through helpers.

use super::*;

#[test]
fn exact_device_selection_isolates_refusals() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("faber.toml"), "[package]\nname = \"selection_probe\"\nversion = \"0.1.0\"\n[build]\nkind = \"bin\"\n[paths]\nentry = \"main.fab\"\n").unwrap();
    std::fs::write(
        dir.path().join("src/main.fab"),
        r#"+++ toml
locale = "en"
+++ faber
main {}
+++ faber test
@ public
kernel fill(mut tensor<i32, [2]> y) → void {
    for from y at [i] thread lane { y[[i]] ← 7 }
}
@ kernel
@ public
fn wide(tensor<i64, [1]> a, mut tensor<i64, [1]> o) → void {
    for from o at [i] thread lane let old { o[[i]] ← (a[[i]] + 1) / 2 }
}
@ kernel
@ public
fn second_wide(tensor<i64, [1]> a, mut tensor<i64, [1]> o) → void {
    for from o at [i] thread lane let old { o[[i]] ← (a[[i]] + 1) / 2 }
}
fn add_one(i32 n) → i32 { return n + 1 }
fn call_wide(tensor<i64, [1]> a, mut tensor<i64, [1]> o) → void {
    wide(a, mut o)
}
test "good" {
    let i32 offset ← 1
    let (i32) capture → i32 plus ← fn (i32 x) capture → i32 ∴ x + offset
    assert plus(2) ≡ 3 ∷ i32
    let (i32) → i32 callback ← add_one
    assert callback(3) ≡ 4 ∷ i32
    mut tensor<i32, [2]> out ← ti32[2] {}
    fill(mut out)
    assert out[[0]] ≡ 7 ∷ i32
}
test "good again" {
    mut i32 total ← 0
    for from [1, 2, 3] let n { total ← total + n }
    assert total ≡ 6 ∷ i32
    mut tensor<i32, [2]> out ← ti32[2] {}
    fill(mut out)
    assert out[[1]] ≡ 7 ∷ i32
}
test "bad" {
    mut tensor<i64, [1]> a ← ti64[1] {}
    mut tensor<i64, [1]> o ← ti64[1] {}
    call_wide(a, mut o)
}
test "bad again" {
    mut tensor<i64, [1]> a ← ti64[1] {}
    mut tensor<i64, [1]> o ← ti64[1] {}
    second_wide(a, mut o)
}
"#,
    )
    .unwrap();
    let target =
        package::executed_lane_analysis_target(&package::product_locale_base(), dir.path())
            .unwrap();
    let (config, _) = package::config_with_locale(target, dir.path(), None, None).unwrap();
    for (filters, passed, blocked) in [
        (vec!["good"], 1, 0),
        (vec!["good", "good again"], 2, 0),
        (vec!["bad"], 0, 1),
        (vec!["bad again"], 0, 1),
        (vec!["bad", "bad again"], 0, 2),
        (vec!["good", "bad"], 1, 1),
        (vec![], 2, 2),
    ] {
        let options = TestRunOptions {
            filters: filters.into_iter().map(str::to_owned).collect(),
            exact: true,
            jobs: 1,
            ..Default::default()
        };
        let device = DeviceSessionOptions {
            cpu_session: true,
            ..Default::default()
        };
        let (report, _, _) =
            run_package_with_options(&config, dir.path(), &options, device, None, false, false)
                .unwrap();
        assert_eq!(
            (report.passed(), report.blocked(), report.failed()),
            (passed, blocked, 0),
            "{report:?}"
        );
        for result in &report.results {
            if let CaseOutcome::Blocked { reason } = &result.outcome {
                assert!(reason.contains("wide-integer-carrier"), "{reason}");
                match result.name.as_str() {
                    "bad" => assert!(
                        reason.contains("wide") && !reason.contains("second_wide"),
                        "{reason}"
                    ),
                    "bad again" => assert!(reason.contains("second_wide"), "{reason}"),
                    name => panic!("unexpected blocked case {name}: {reason}"),
                }
            }
        }
    }
}

#[test]
fn selected_closure_reaches_its_refused_kernel() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("faber.toml"), "[package]\nname = \"closure_selection\"\nversion = \"0.1.0\"\n[build]\nkind = \"bin\"\n[paths]\nentry = \"main.fab\"\n").unwrap();
    std::fs::write(
        dir.path().join("src/main.fab"),
        r#"+++ toml
locale = "en"
+++ faber
main {}
+++ faber test
@ public
kernel fill(mut tensor<i32, [1]> o) → void {
    for from o at [i] thread lane { o[[i]] ← 7 }
}
fn require_fill() → i32 {
    mut tensor<i32, [1]> o ← ti32[1] {}
    fill(mut o)
    return o[[0]]
}
@ kernel
@ public
fn wide(tensor<i64, [1]> a, mut tensor<i64, [1]> o) → void {
    for from o at [i] thread lane let old { o[[i]] ← (a[[i]] + 1) / 2 }
}
fn require_wide() → i32 {
    mut tensor<i64, [1]> a ← ti64[1] {}
    mut tensor<i64, [1]> o ← ti64[1] {}
    wide(a, mut o)
    return 1
}
test "closure" {
    let i32 offset ← 1
    let (i32) capture → i32 callback ← fn (i32 x) capture → i32 ∴ require_wide() + x + offset
    assert callback(1) ≡ 3 ∷ i32
}
test "working closure" {
    let i32 offset ← 1
    let (i32) capture → i32 callback ← fn (i32 x) capture → i32 ∴ require_fill() + x + offset
    assert callback(1) ≡ 9 ∷ i32
}
test "unrelated" { assert 1 ≡ 1 ∷ i32 }
"#,
    )
    .unwrap();
    let target =
        package::executed_lane_analysis_target(&package::product_locale_base(), dir.path())
            .unwrap();
    let (config, _) = package::config_with_locale(target, dir.path(), None, None).unwrap();
    for (filters, passed, blocked) in [
        (vec!["unrelated"], 1, 0),
        (vec!["working closure"], 1, 0),
        (vec!["closure"], 0, 1),
        (vec!["closure", "working closure"], 1, 1),
        (vec![], 2, 1),
    ] {
        let options = TestRunOptions {
            filters: filters.into_iter().map(str::to_owned).collect(),
            exact: true,
            jobs: 1,
            ..Default::default()
        };
        let device = DeviceSessionOptions {
            cpu_session: true,
            ..Default::default()
        };
        let (report, _, _) =
            run_package_with_options(&config, dir.path(), &options, device, None, false, false)
                .unwrap();
        assert_eq!(
            (report.passed(), report.blocked(), report.failed()),
            (passed, blocked, 0),
            "{report:?}"
        );
        for result in &report.results {
            if let CaseOutcome::Blocked { reason } = &result.outcome {
                assert_eq!(result.name, "closure");
                assert!(
                    reason.contains("wide") && reason.contains("wide-integer-carrier"),
                    "{reason}"
                );
            }
        }
    }
}
