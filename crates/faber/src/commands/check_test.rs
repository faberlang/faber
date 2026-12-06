use radix::module::diagnostics::DiagnosticId;
use std::process::Command;

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_resolves_parent_relative_package_from_nested_cwd() {
    let root = tempfile::tempdir().expect("create check fixture root");
    let package = root.path().join("sibling");
    let nested = root.path().join("nested");
    std::fs::create_dir_all(package.join("src")).expect("create package source");
    std::fs::create_dir_all(&nested).expect("create nested cwd");
    std::fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "relative-check"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    std::fs::write(package.join("src/main.fab"), "main {}\n").expect("write source");
    let package = package.canonicalize().expect("canonicalize package root");

    let binary = super::format_test::faber_binary()
        .canonicalize()
        .expect("locate faber binary");
    let output = Command::new(binary)
        .current_dir(&nested)
        .args(["check", "../sibling"])
        .output()
        .expect("run faber check");
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "parent-relative package check must succeed:\nstdout: {}\nstderr: {stderr}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        stderr.contains(&format!("ok: {}", package.display())),
        "successful check must report that analysis ran for the resolved package:\n{stderr}"
    );
    assert!(
        !stderr.contains("No such file or directory"),
        "an existing parent-relative package must not report ENOENT:\n{stderr}"
    );
}

/// A bodyless function in an `en` file: expanded check output is the default,
/// and `--no-diagnostics` preserves the compact form.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_default_prints_help_and_no_diagnostics_keeps_the_compact_form() {
    let root = tempfile::tempdir().expect("create check fixture root");
    let file = root.path().join("bodyless.fab");
    std::fs::write(
        &file,
        "+++\nlocale = \"en\"\n+++\nfn parse(string s) -> string\n",
    )
    .expect("write source");
    let binary = super::format_test::faber_binary()
        .canonicalize()
        .expect("locate faber binary");

    let plain = Command::new(&binary)
        .args(["check", "--no-diagnostics"])
        .arg(&file)
        .output()
        .expect("run faber check");
    let plain = String::from_utf8_lossy(&plain.stderr);
    assert!(
        plain.contains(&format!(
            "error[{}]",
            DiagnosticId::FunctionBodyAbsent.code()
        )),
        "--no-diagnostics keeps the code header:\n{plain}"
    );
    assert!(
        !plain.contains("expected function body"),
        "--no-diagnostics omits message prose:\n{plain}"
    );
    assert!(
        !plain.contains("help:"),
        "compact output omits help:\n{plain}"
    );

    let expanded = Command::new(&binary)
        .args(["check"])
        .arg(&file)
        .output()
        .expect("run faber check");
    let expanded = String::from_utf8_lossy(&expanded.stderr);
    assert!(
        expanded.contains("expected function body for 'fn' declaration"),
        "default diagnostics names the en keyword:\n{expanded}"
    );
    assert!(
        expanded.contains("\nhelp:"),
        "default diagnostics shows the help text:\n{expanded}"
    );
    assert!(
        !expanded.contains("'functio'"),
        "the default diagnostic must not print the Latin keyword:\n{expanded}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn single_file_check_honours_reader_locale_override() {
    let root = tempfile::tempdir().expect("create check fixture root");
    let file = root.path().join("latin.fab");
    std::fs::write(&file, "@ publica\nfunctio salve() { }\n").expect("write source");

    let (without_locale, stderr) = run_check(&[], &file);
    assert!(
        !without_locale,
        "Latin syntax must fail under the default locale:\n{stderr}"
    );

    let (with_locale, stderr) = run_check(&["--locale", "la"], &file);
    assert!(with_locale, "--locale la must read Latin syntax:\n{stderr}");
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn single_file_check_honours_diagnostics_locale_override() {
    let root = tempfile::tempdir().expect("create check fixture root");
    let file = root.path().join("broken.fab");
    std::fs::write(&file, "fn parse(string s) -> string\n").expect("write source");

    let (_, english) = run_check(&[], &file);
    let (_, latin) = run_check(&["--diagnostics-locale", "la"], &file);
    assert!(
        english.contains("expected function body"),
        "English diagnostic:\n{english}"
    );
    assert_ne!(
        english, latin,
        "diagnostic locale must affect single-file output"
    );
    assert!(
        latin.contains(&format!(
            "error[{}]",
            DiagnosticId::FunctionBodyAbsent.code()
        )),
        "diagnostic identity remains stable:\n{latin}"
    );
}

fn run_check(args: &[&str], path: &std::path::Path) -> (bool, String) {
    let binary = super::format_test::faber_binary()
        .canonicalize()
        .expect("locate faber binary");
    let output = Command::new(binary)
        .arg("check")
        .args(args)
        .arg(path)
        .output()
        .expect("run faber check");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// A subcommand CLI whose root carries an exit expression passes semantic
/// analysis, but the MIR package lowering refuses that surface
/// (`package_mir_cli_surface_unsupported_not_yet`). Plain `check` never lowers. This
/// is the stable fixture for "checks but does not lower": the plumbing under
/// test is the opt-in flag, the located named issue and the final line, not
/// which construct is unsupported today. If lowering learns this surface,
/// pick another checks-but-does-not-lower construct from
/// `scripta/check-lower-sweep.known`.
const CHECKS_BUT_DOES_NOT_LOWER_SOURCE: &str = r#"+++
locale = "en"
+++
@ cli "tool"
main args a exit 3 { }
@ command "greet"
fn greet() { }
"#;

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_reports_a_program_that_checks_but_does_not_lower() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("cli_surface.fab");
    std::fs::write(&file, CHECKS_BUT_DOES_NOT_LOWER_SOURCE).expect("write source");

    let (plain_ok, plain) = run_check(&[], &file);
    assert!(
        plain_ok,
        "plain check stays semantic analysis only:\n{plain}"
    );
    let not_yet_code = DiagnosticId::PackageFeatureNotYet.code();
    assert!(
        !plain.contains(not_yet_code),
        "plain check never lowers:\n{plain}"
    );

    let (lower_ok, lower) = run_check(&["--lower"], &file);
    assert!(
        !lower_ok,
        "--lower must fail a program that does not lower:\n{lower}"
    );
    assert!(
        lower.contains(&format!("error[{not_yet_code}]")),
        "the lowering failure keeps its flat diagnostic code:\n{lower}"
    );
    assert!(
        lower.contains(&format!(
            "{}: {}",
            file.display(),
            faber_cli::package::CHECKS_BUT_DOES_NOT_LOWER
        )),
        "the run ends on the checks-but-does-not-lower line:\n{lower}"
    );
    assert!(
        !lower.contains("ok: "),
        "no ok line after a lowering failure:\n{lower}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_accepts_a_program_that_lowers() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("lowers.fab");
    std::fs::write(
        &file,
        "+++\nlocale = \"en\"\n+++\nfn f() → int { for ∞ { return 3 } }\nmain { print f() }\n",
    )
    .expect("write source");
    let (ok, stderr) = run_check(&["--lower"], &file);
    assert!(ok, "a program that lowers passes --lower:\n{stderr}");
    assert!(
        stderr.contains(&format!("ok: {}", file.display())),
        "{stderr}"
    );
}

/// An omitted bare-`optional` argument lowers: the placeholder the caller keeps
/// for the missing position validates as the parameter's declared slot.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_accepts_the_optional_parameter_exemplar() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/functio/sponte-vel.fab")
        .canonicalize()
        .expect("locate the sponte/vel exemplar");
    let (ok, stderr) = run_check(&["--lower"], &path);
    assert!(
        ok,
        "omitted optional and defaulted call arguments lower:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("ok: {}", path.display())),
        "successful lowering reports the input path:\n{stderr}"
    );
}

/// Default expanded diagnostics render the lowering failure with its named issue too.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_diagnostics_mode_keeps_the_named_issue() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("located.fab");
    std::fs::write(&file, CHECKS_BUT_DOES_NOT_LOWER_SOURCE).expect("write source");
    let (ok, stderr) = run_check(&["--lower"], &file);
    assert!(!ok, "{stderr}");
    assert!(
        stderr.contains(&format!(
            "error[{}]",
            DiagnosticId::PackageFeatureNotYet.code()
        )),
        "default diagnostics keeps the flat diagnostic code:\n{stderr}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_accepts_a_single_command_cli_with_a_required_operand() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/operandus/operandus.fab")
        .canonicalize()
        .expect("locate operandus exemplar");
    let (ok, stderr) = run_check(&["--lower"], &path);
    assert!(
        ok,
        "a single-command CLI with a required operand lowers:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("ok: {}", path.display())),
        "successful lowering reports the input path:\n{stderr}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_accepts_a_subcommand_cli_without_argumenta() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/annotation/cli/cli.fab")
        .canonicalize()
        .expect("locate CLI exemplar");
    let (ok, stderr) = run_check(&["--lower"], &path);
    assert!(ok, "a subcommand CLI without argumenta lowers:\n{stderr}");
    assert!(
        stderr.contains(&format!("ok: {}", path.display())),
        "successful lowering reports the input path:\n{stderr}"
    );
}

/// A library package has no entry unit: `--lower` lowers each module on its own.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_lowers_each_module_of_a_package_without_an_entry() {
    let root = tempfile::tempdir().expect("create fixture root");
    std::fs::create_dir_all(root.path().join("src")).expect("create src");
    std::fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"entryless\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n\n[library]\nprovider = \"entryless\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    std::fs::write(
        root.path().join("src/one.fab"),
        "fn one() → int { return 1 }\n",
    )
    .expect("write module");
    std::fs::write(
        root.path().join("src/two.fab"),
        "fn two() → int { return 2 }\n",
    )
    .expect("write module");
    let (ok, stderr) = run_check(&["--lower"], root.path());
    assert!(
        ok,
        "an entryless library whose modules lower passes:\n{stderr}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_lower_cannot_combine_with_air_or_permissive_or_stdin() {
    use clap::Parser;
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "check", "--lower", "--air", "x.fab"]).is_err()
    );
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "check", "--lower", "--permissive", "x.fab"])
            .is_err()
    );
    let binary = super::format_test::faber_binary()
        .canonicalize()
        .expect("locate faber binary");
    let output = Command::new(binary)
        .args(["check", "--lower", "-"])
        .output()
        .expect("run faber check --lower -");
    assert!(!output.status.success(), "stdin has no package to lower");
}

/// Two bodyless functions: two errors, one explain footer for the first.
const TWO_ERRORS_SOURCE: &str =
    "+++\nlocale = \"en\"\n+++\nfn parse(string s) -> string\nfn other(string s) -> string\n";

fn run_faber_stderr(args: &[&str], path: &std::path::Path) -> String {
    let binary = super::format_test::faber_binary()
        .canonicalize()
        .expect("locate faber binary");
    let output = Command::new(binary)
        .args(args)
        .arg(path)
        .output()
        .expect("run faber");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The footer is generated once per run, for the first error, in the default
/// form; `--no-diagnostics` has none.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_default_prints_one_explain_footer_for_the_first_error() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("two.fab");
    std::fs::write(&file, TWO_ERRORS_SOURCE).expect("write source");

    let default = run_faber_stderr(&["check"], &file);
    assert!(
        default.matches("error[").count() >= 2 || default.matches("\nhelp:").count() >= 2,
        "the fixture must report two errors:\n{default}"
    );
    assert_eq!(
        default
            .matches(&format!(
                "explain: faber explain {}",
                DiagnosticId::FunctionBodyAbsent.code()
            ))
            .count(),
        1,
        "one footer, for the first error:\n{default}"
    );

    let compact = run_faber_stderr(&["check", "--no-diagnostics"], &file);
    assert!(
        !compact.contains("explain: faber explain"),
        "--no-diagnostics has no footer:\n{compact}"
    );
}

/// A bodyless function produces a diagnostic on each route: the public
/// Cranelift build route and the runner/formatter routes all retain the help
/// footer by default and omit it under `--no-diagnostics`.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn run_build_and_format_print_help_by_default_and_omit_it_when_disabled() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("bodyless.fab");
    std::fs::write(
        &file,
        "+++\nlocale = \"en\"\n+++\nfn parse(string s) -> string\n",
    )
    .expect("write source");

    // The public Cranelift target exercises build diagnostics without relying
    // on the private Rust backend.
    let mut commands = vec![vec!["run"], vec!["format"]];
    if cfg!(feature = "mir-clif") {
        commands.push(vec!["build", "--target", "clif"]);
    }
    for args in commands {
        let command = args[0];
        let default = run_faber_stderr(&args, &file);
        assert!(
            default.contains("\nhelp:"),
            "`faber {command}` prints the help line by default:\n{default}"
        );
        assert_eq!(
            default.matches("explain: faber explain").count(),
            1,
            "`faber {command}` prints one footer:\n{default}"
        );
        let mut compact_args = args.clone();
        compact_args.push("--no-diagnostics");
        let compact = run_faber_stderr(&compact_args, &file);
        assert!(
            !compact.contains("help:") && !compact.contains("explain: faber explain"),
            "`faber {command} --no-diagnostics` is compact:\n{compact}"
        );
        assert!(
            compact.contains(DiagnosticId::FunctionBodyAbsent.code()),
            "`faber {command} --no-diagnostics` keeps the code:\n{compact}"
        );
    }
}

// ---------------------------------------------------------------------------
// `faber check --target T`: check agrees with build
// ---------------------------------------------------------------------------

/// An async stream with an await-binding: Go emits the stream as a lazy iterator and materializes
/// the awaited call synchronously, while Rust accepts the same posture.
const CHECK_TARGET_ASYNC_SOURCE: &str = "\
+++
locale = \"la\"
+++
functio responde() fiet → numerus {
    redde 1
}

functio stream() fiet fiunt → numerus {
    sit numerus n ↢ responde()
    cede n
}
";

/// A decimal method call: checks clean on every target, and the C emitter
/// refuses it at codegen (`CODEGEN001:c_target_unsupported_not_yet`) — a refusal only
/// the target-refusal step can see, never the analysis pass.
const CHECK_TARGET_DECIMAL_SOURCE: &str = "\
+++
locale = \"en\"
+++
main {
    let d64 x ← 1.5
    let d64 y ← x.sign()
    print y
}
";

#[cfg(all(feature = "hir-go", feature = "hir-rust"))]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_target_accepts_go_async_stream_and_rust() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("stream.fab");
    std::fs::write(&file, CHECK_TARGET_ASYNC_SOURCE).expect("write source");
    let binary = super::format_test::faber_binary();

    let go = Command::new(&binary)
        .args(["check", "--target", "go"])
        .arg(&file)
        .output()
        .expect("run faber check --target go");
    assert!(
        go.status.success(),
        "the Go emitter must accept async streams and await them synchronously:\n{}",
        String::from_utf8_lossy(&go.stderr)
    );

    #[cfg(feature = "hir-rust")]
    {
        let rust = Command::new(&binary)
            .args(["check", "--target", "rust"])
            .arg(&file)
            .output()
            .expect("run faber check --target rust");
        assert!(
            rust.status.success(),
            "the Rust target compiles the same program:\n{}",
            String::from_utf8_lossy(&rust.stderr)
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_target_reports_codegen_refusals_analysis_cannot_see() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("decimal.fab");
    std::fs::write(&file, CHECK_TARGET_DECIMAL_SOURCE).expect("write source");
    let binary = super::format_test::faber_binary();

    let c = Command::new(&binary)
        .args(["check", "--target", "c"])
        .arg(&file)
        .output()
        .expect("run faber check --target c");
    assert_eq!(
        c.status.code(),
        Some(65),
        "the C emitter's refusal must fail check --target c"
    );
    let stderr = String::from_utf8_lossy(&c.stderr);
    assert!(
        stderr.contains(&format!(
            "error[{}]",
            DiagnosticId::CodegenUnsupportedNotYet.code()
        )),
        "refusal identity is flat code, never prose:\n{stderr}"
    );

    #[cfg(feature = "hir-rust")]
    {
        let rust = Command::new(&binary)
            .args(["check", "--target", "rust"])
            .arg(&file)
            .output()
            .expect("run faber check --target rust");
        assert!(
            rust.status.success(),
            "the Rust target compiles the same program:\n{}",
            String::from_utf8_lossy(&rust.stderr)
        );
    }
}

#[cfg(all(feature = "hir-go", feature = "hir-rust"))]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn plain_check_uses_a_manifest_declared_target_and_the_flag_wins() {
    let root = tempfile::tempdir().expect("create fixture root");
    let package = root.path().join("declared");
    std::fs::create_dir_all(package.join("src")).expect("create package source");
    let manifest = package.join("faber.toml");
    std::fs::write(
        &manifest,
        r#"
[package]
name = "declared"
version = "0.1.0"
edition = "balbus"

[build]
target = "go"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    std::fs::write(package.join("src/main.fab"), CHECK_TARGET_ASYNC_SOURCE).expect("write source");
    let binary = super::format_test::faber_binary();

    let plain = Command::new(&binary)
        .args(["check"])
        .arg(&package)
        .output()
        .expect("run faber check");
    assert!(
        plain.status.success(),
        "plain check must accept async streams for the declared Go target:\n{}",
        String::from_utf8_lossy(&plain.stderr)
    );

    // An explicit --target beats the manifest's declaration, as in build.
    let explicit = Command::new(&binary)
        .args(["check", "--target", "rust"])
        .arg(&package)
        .output()
        .expect("run faber check --target rust");
    assert!(
        explicit.status.success(),
        "an explicit --target overrides the declared one:\n{}",
        String::from_utf8_lossy(&explicit.stderr)
    );

    // Without a declaration plain check stays analysis-only.
    std::fs::write(
        &manifest,
        r#"
[package]
name = "declared"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("rewrite manifest");
    let undeclared = Command::new(&binary)
        .args(["check"])
        .arg(&package)
        .output()
        .expect("run faber check");
    assert!(
        undeclared.status.success(),
        "a declaration-less manifest never triggers compilation:\n{}",
        String::from_utf8_lossy(&undeclared.stderr)
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn plain_check_on_a_library_declaring_clif_keeps_the_library_contract() {
    let root = tempfile::tempdir().expect("create fixture root");
    let package = root.path().join("gradi");
    std::fs::create_dir_all(package.join("src")).expect("create library source");
    std::fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "gradi"
version = "1.0.0"
edition = "balbus"

[library]
provider = "gradi"

[paths]
source = "src"

[build]
kind = "lib"
target = "clif"
targets = ["clif"]

[locale]
locale = "en"
"#,
    )
    .expect("write manifest");
    std::fs::write(
        package.join("src/nn.fab"),
        "@ public\nfn scale(int x, int y) → int {\n    return x + y\n}\n",
    )
    .expect("write source");
    let binary = super::format_test::faber_binary();

    // The `scripta/check-compile` contract of the green libraries: plain
    // `faber check <lib-root>` exits 0. A library has no entry unit and no
    // artifact build of its own; its declared `[build] target` names the lane
    // its consumers link it under, so plain check stays analysis-only under
    // it instead of demanding the fmir image a manifest-driven build cannot
    // produce from a library.
    let plain = Command::new(&binary)
        .args(["check"])
        .arg(&package)
        .output()
        .expect("run plain faber check on the library");
    let stderr = String::from_utf8_lossy(&plain.stderr);
    assert!(
        plain.status.success(),
        "plain check on a library declaring target = \"clif\" must keep working:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("ok: {}", package.display())),
        "a green library checks ok under its declared target:\n{stderr}"
    );

    let isolated = tempfile::tempdir().expect("isolate external emitter discovery");
    for target in ["fmir", "fmir-text"] {
        let check = Command::new(&binary)
            .args(["check", "--target", target])
            .arg(&package)
            .output()
            .expect("run check with retired target");
        assert_eq!(check.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&check.stderr).contains("invalid value"));

        let build = Command::new(&binary)
            .env("HOME", isolated.path())
            .env("USERPROFILE", isolated.path())
            .env("PATH", isolated.path())
            .args(["build", "--target", target])
            .arg(&package)
            .output()
            .expect("run build with retired target");
        assert_eq!(
            build.status.code(),
            Some(faber_cli::exit_status::UNAVAILABLE)
        );
        assert!(
            String::from_utf8_lossy(&build.stderr)
                .contains(&format!("no executable `faber-emit-{target}`"))
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_target_needs_a_path_not_stdin() {
    // Other tests can change the test process's cwd in parallel. Give this
    // child a private cwd rather than inheriting that process-wide state.
    let cwd = tempfile::tempdir().expect("create isolated cwd");
    let binary = super::format_test::faber_binary();
    let mut child = Command::new(&binary)
        .current_dir(cwd.path())
        .args(["check", "--target", "rust"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn faber check --target with stdin");
    use std::io::Write as _;
    child
        .stdin
        .as_mut()
        .expect("open stdin")
        .write_all(b"main {}\n")
        .expect("write stdin");
    let output = child.wait_with_output().expect("run faber check --target");
    assert_eq!(
        output.status.code(),
        Some(64),
        "stdin has no build route, so --target is a usage error"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("check --target") && stderr.contains("not stdin"),
        "the usage error names the flag and the missing path:\n{stderr}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_target_refuses_a_target_this_build_lacks() {
    let root = tempfile::tempdir().expect("create fixture root");
    let file = root.path().join("plain.fab");
    std::fs::write(&file, "main {}\n").expect("write source");
    let binary = super::format_test::faber_binary();

    // `basic` is default-off and absent from every product build, exactly as
    // `faber build -t basic` refuses.
    let output = Command::new(&binary)
        .args(["check", "--target", "basic"])
        .arg(&file)
        .output()
        .expect("run faber check --target basic");
    assert_eq!(
        output.status.code(),
        Some(69),
        "a target this build lacks is unavailable, not a data error"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!(
            "error[{}]",
            DiagnosticId::TargetNotInThisBuild.code()
        )),
        "refusal identity is flat code, never prose:\n{stderr}"
    );
}

#[test]
fn ignored_root_main_advice_respects_package_layout_and_explicit_file() {
    let dir = tempfile::tempdir().expect("temp directory");
    crate::commands::init::scaffold(dir.path(), "demo").expect("scaffold");
    faber_cli::library::configure_embedded_library_home_if_unset();
    assert!(!super::ignored_root_main(dir.path(), None));
    std::fs::write(dir.path().join("main.fab"), "main {}\n").unwrap();
    assert!(super::ignored_root_main(dir.path(), None));
    assert!(!super::ignored_root_main(
        &dir.path().join("main.fab"),
        None
    ));
    let manifest = dir.path().join("faber.toml");
    let text = std::fs::read_to_string(&manifest)
        .unwrap()
        .replace("source = \"src\"", "source = \".\"");
    std::fs::write(manifest, text).unwrap();
    assert!(!super::ignored_root_main(dir.path(), None));
}
