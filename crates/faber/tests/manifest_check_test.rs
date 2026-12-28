//! Subprocess + in-process checks for the `faber.toml` `[check]`
//! `complexity-budget` manifest key and its layering.
//!
//! Layering under test: CLI `--complexity-budget` beats the manifest
//! `[check] complexity-budget` key, which beats the driver's baked default
//! (12). Identity assertions target the rendered label
//! `WARN027:complexity_budget_exceeded` (catalog code + issue), never
//! free-form prose. Warn-count differentials prove which budget reached
//! the pass: `fiver` scores 5 (4 standalone `si`), `steady` scores 12,
//! `branchy` scores 13 — so the counts pin budget 4 (3 warns), the default
//! 12 (1 warn), and the override (1 warn at CLI 12 where the manifest's 4
//! alone would give 3).

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const WARN_LABEL: &str = "W0046";

const MAIN_FAB: &str = r#"+++
locale = "en"
+++

fn fiver(signed seed) → signed {
    mut _ n ← 0
    if seed ≡ 1 { n ← 1 }
    if seed ≡ 2 { n ← 2 }
    if seed ≡ 3 { n ← 3 }
    if seed ≡ 4 { n ← 4 }
    if seed ≡ 5 { n ← 5 }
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

main {
    let _ five ← fiver(3)
    let _ hushed ← steady(4)
    let _ loud ← branchy(5)
    print "probe"
}
"#;

/// The manifest body without the `[check]` section; `[check]` variants
/// append their own section.
const MANIFEST_BASE: &str = r#"
[package]
name = "manifest-budget-check"

[paths]
source = "src"
entry = "main.fab"
"#;

fn manifest_check_package(label: &str, check_section: Option<&str>) -> TempDir {
    let package = TempDir::new("faber-manifest-check", label);
    let src = package.join("src");
    fs::create_dir_all(&src).expect("create src");
    let manifest = match check_section {
        Some(section) => format!("{MANIFEST_BASE}\n{section}\n"),
        None => format!("{MANIFEST_BASE}\n"),
    };
    fs::write(package.join("faber.toml"), manifest).expect("write manifest");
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

/// Write a bare manifest for in-process parse checks and return its path.
fn write_bare_manifest(root: &TempDir, extra_section: Option<&str>) -> std::path::PathBuf {
    let path = root.join("faber.toml");
    let body = match extra_section {
        Some(section) => format!("[package]\nname = \"manifest-check\"\n\n{section}\n"),
        None => "[package]\nname = \"manifest-check\"\n".to_owned(),
    };
    fs::write(&path, body).expect("write bare manifest");
    path
}

#[test]
fn manifest_check_budget_warns_without_cli_flag() {
    let package = manifest_check_package("warn", Some("[check]\ncomplexity-budget = 4\n"));
    let (_, stderr, code) = run_faber_check(&["check"], &package);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    // Manifest budget 4: fiver (5), steady (12), and branchy (13) all
    // exceed it — including the score-5 function the layering pins.
    assert_eq!(warn_count(&stderr), 3, "stderr:\n{stderr}");
}

#[test]
fn manifest_check_cli_flag_beats_manifest_key() {
    let package = manifest_check_package("override", Some("[check]\ncomplexity-budget = 4\n"));
    let (_, stderr, code) = run_faber_check(&["check", "--complexity-budget", "12"], &package);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    // CLI 12 wins over the manifest's 4: only branchy (13) warns. Had the
    // manifest key won, all three functions would warn (3).
    assert_eq!(warn_count(&stderr), 1, "stderr:\n{stderr}");
}

#[test]
fn manifest_check_absent_key_absent_flag_baked_default() {
    let package = manifest_check_package("default", None);
    let (_, stderr, code) = run_faber_check(&["check"], &package);
    assert_eq!(code, Some(0), "warn-only complexity must exit 0:\n{stderr}");
    // Baked default 12: branchy (13) warns, steady (12) and fiver (5) stay
    // silent.
    assert_eq!(warn_count(&stderr), 1, "stderr:\n{stderr}");
}

#[test]
fn manifest_check_without_section_parses_in_both_views() {
    let root = TempDir::new("faber-manifest-check", "bare");
    let path = write_bare_manifest(&root, None);
    let product = faber_cli::package::read_manifest(&path).expect("product view parses");
    assert!(
        product.check.complexity_budget.is_none()
            && product.check.kernel_complexity_budget.is_none(),
        "absent [check] must deserialize to the default section"
    );
    radix::program::manifest::read_manifest(&path)
        .expect("compiler projection parses a manifest without [check]");
}

#[test]
fn manifest_check_projection_tolerates_check_table() {
    // Read-only tolerance proof: the radix-program compiler projection does
    // not declare `[check]` and must keep parsing a manifest that carries
    // it as an unknown product table (ownership-freeze, RP0 — no edit).
    let root = TempDir::new("faber-manifest-check", "tolerated");
    let path = write_bare_manifest(&root, Some("[check]\ncomplexity-budget = 4\n"));
    radix::program::manifest::read_manifest(&path)
        .expect("compiler projection tolerates [check] as an unknown table");
}

#[test]
fn manifest_check_unknown_key_fails_closed() {
    let bad_section = "[check]\nbogus-budget = 1\n";
    // Product view rejects the unknown key (deny_unknown_fields).
    let root = TempDir::new("faber-manifest-check", "unknown-key");
    let path = write_bare_manifest(&root, Some(bad_section));
    assert!(
        faber_cli::package::read_manifest(&path).is_err(),
        "product view must reject unknown keys inside [check]"
    );
    // The check command fails closed on the strict product-view manifest
    // validation seam, naming the offending key.
    let package = manifest_check_package("unknown-key", Some(bad_section));
    let (_, stderr, code) = run_faber_check(&["check"], &package);
    assert_ne!(
        code,
        Some(0),
        "unknown [check] key must fail closed:\n{stderr}"
    );
    assert_eq!(
        code,
        Some(78),
        "fatal manifest diagnostic exits 78:\n{stderr}"
    );
    assert!(
        stderr.contains("bogus-budget"),
        "the offending key must be named:\n{stderr}"
    );
}

#[test]
fn manifest_check_budget_honored_by_emit_package() {
    // Raised budget (45) suppresses W0046 on `branchy` (13) during `faber emit --package`.
    let quiet_pkg = manifest_check_package("emit-quiet", Some("[check]\ncomplexity-budget = 45\n"));
    let (_, stderr, code) = run_faber_check(&["emit", "-t", "clif", "--package"], &quiet_pkg);
    assert_eq!(code, Some(0), "emit --package must succeed:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        0,
        "manifest complexity-budget = 45 must suppress W0046 on emit --package:\n{stderr}"
    );

    // Lowered budget (4) warns on all 3 functions during `faber emit --package`.
    let strict_pkg =
        manifest_check_package("emit-strict", Some("[check]\ncomplexity-budget = 4\n"));
    let (_, stderr, code) = run_faber_check(&["emit", "-t", "clif", "--package"], &strict_pkg);
    assert_eq!(
        code,
        Some(0),
        "warn-only emit --package must succeed:\n{stderr}"
    );
    assert_eq!(
        warn_count(&stderr),
        3,
        "manifest complexity-budget = 4 must warn on all 3 functions during emit --package:\n{stderr}"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn manifest_check_budget_honored_by_external_plugin_emit_package() {
    use std::os::unix::fs::PermissionsExt;

    let plugin_dir = TempDir::new("faber-manifest-check", "mock-plugin");
    let caps_path = plugin_dir.join("caps.json");
    fs::write(
        &caps_path,
        format!(
            r#"{{"protocol_version":1,"target":"mockbudget","input_tiers":[{{"tier":"hir","schema_version":{}}}],"supports_package":true}}"#,
            radix_hir_fhir::SCHEMA_VERSION
        ),
    )
    .expect("write caps");
    let plugin_bin = plugin_dir.join("faber-emit-mockbudget");
    fs::write(
        &plugin_bin,
        format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat '{}'; else printf 'ok\\n'; fi\n",
            caps_path.display()
        ),
    )
    .expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_bin)
        .expect("stat plugin")
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_bin, perms).expect("chmod plugin");

    let path_env = format!(
        "{}:{}",
        plugin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    let quiet_pkg =
        manifest_check_package("ext-emit-quiet", Some("[check]\ncomplexity-budget = 45\n"));
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .env("PATH", &path_env)
        .args(["emit", "-t", "mockbudget", "--package"])
        .arg(&*quiet_pkg)
        .stdin(Stdio::null())
        .output()
        .expect("spawn external emit --package");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stderr:\n{stderr}");
    assert_eq!(
        warn_count(&stderr),
        0,
        "external plugin emit --package must honor [check] complexity-budget = 45:\n{stderr}"
    );
}

#[test]
fn manifest_header_comment_budget_raises_and_disables_w0070() {
    let header = (1..=12)
        .map(|i| format!("# header line {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let main_src = format!("+++\nlocale = \"en\"\n+++\n\n{header}\nmain {{}}\n");

    let make_pkg = |label: &str, check_section: Option<&str>| {
        let package = TempDir::new("faber-manifest-header", label);
        let src = package.join("src");
        fs::create_dir_all(&src).expect("create src");
        let manifest = match check_section {
            Some(section) => format!("{MANIFEST_BASE}\n{section}\n"),
            None => format!("{MANIFEST_BASE}\n"),
        };
        fs::write(package.join("faber.toml"), manifest).expect("write manifest");
        fs::write(src.join("main.fab"), &main_src).expect("write entry");
        package
    };

    let default_pkg = make_pkg("default", None);
    let (_, stderr, code) = run_faber_check(&["check"], &default_pkg);
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert_eq!(
        stderr.matches("W0070").count(),
        1,
        "default header budget (10) must warn on 12-line header:\n{stderr}"
    );

    let raised_pkg = make_pkg("raised", Some("[check]\nheader-comment-budget = 20\n"));
    let (_, stderr, code) = run_faber_check(&["check"], &raised_pkg);
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert_eq!(
        stderr.matches("W0070").count(),
        0,
        "header-comment-budget = 20 must silence 12-line header:\n{stderr}"
    );

    let disabled_pkg = make_pkg("disabled", Some("[check]\nheader-comment-budget = 0\n"));
    let (_, stderr, code) = run_faber_check(&["check"], &disabled_pkg);
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert_eq!(
        stderr.matches("W0070").count(),
        0,
        "header-comment-budget = 0 must disable W0070:\n{stderr}"
    );
}

#[test]
fn manifest_check_parses_header_comment_budget_zero() {
    let root = TempDir::new("faber-manifest-header-parse", "zero");
    let path = write_bare_manifest(&root, Some("[check]\nheader-comment-budget = 0\n"));
    let product = faber_cli::package::read_manifest(&path)
        .expect("load product manifest with header-comment-budget = 0");
    assert_eq!(product.check.header_comment_budget, Some(0));
}

#[test]
fn header_comment_policy_and_test_section_exclusion() {
    let long_header = (1..=12)
        .map(|i| format!("# header line {i}"))
        .collect::<Vec<_>>()
        .join("\n");

    let root = TempDir::new("faber-header-policy", "suite");

    // 1. W0070 is in `style`, while W0071 is ungrouped (`--allow style` keeps W0071 active).
    let license_file = root.join("license.fab");
    fs::write(
        &license_file,
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n# SPDX-License-Identifier: MIT\n{long_header}\nmain {{}}\n"),
    )
    .expect("write license.fab");

    let (_, stderr, code) = run_faber_check(&["check", "--allow", "style"], &license_file);
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert_eq!(stderr.matches("W0070").count(), 0, "stderr:\n{stderr}");
    assert_eq!(
        stderr.matches("W0071").count(),
        1,
        "--allow style must not silence W0071:\n{stderr}"
    );

    let (_, stderr, code) = run_faber_check(&["check", "--allow", "W0071"], &license_file);
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert_eq!(
        stderr.matches("W0071").count(),
        0,
        "--allow W0071 must silence W0071:\n{stderr}"
    );

    // 2. Co-located and standalone `+++ faber test` sections never emit W0070 or W0071.
    let colocated = root.join("colocated.fab");
    fs::write(
        &colocated,
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn ok() → signed {{ return 1 }}\n\n+++ faber test\n# SPDX-License-Identifier: MIT\n{long_header}\ntest \"ok\" {{ assert ok() ≡ 1 }}\n"
        ),
    )
    .expect("write colocated.fab");
    let (_, stderr, code) = run_faber_check(&["check"], &colocated);
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert_eq!(stderr.matches("W0070").count(), 0, "stderr:\n{stderr}");
    assert_eq!(stderr.matches("W0071").count(), 0, "stderr:\n{stderr}");

    let standalone_test = root.join("standalone_test.fab");
    fs::write(
        &standalone_test,
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber test\n# SPDX-License-Identifier: MIT\n{long_header}\ntest \"ok\" {{ assert 1 ≡ 1 }}\n"
        ),
    )
    .expect("write standalone_test.fab");
    let (_, stderr, code) = run_faber_check(&["check"], &standalone_test);
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert_eq!(stderr.matches("W0070").count(), 0, "stderr:\n{stderr}");
    assert_eq!(stderr.matches("W0071").count(), 0, "stderr:\n{stderr}");
}
