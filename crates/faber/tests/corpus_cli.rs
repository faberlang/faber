//! The corpus command judges file and package routes on the selected target.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn smoke_case() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/incipit/salve-munde.fab")
}

fn rust_runtime() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/rust")
        .canonicalize()
        .expect("packet Rust runtime")
}

fn records(output: &[u8]) -> Vec<serde_json::Value> {
    String::from_utf8_lossy(output)
        .lines()
        .map(|line| serde_json::from_str(line).expect("porcelain JSON line"))
        .collect()
}

/// The program every probe case runs: it prints one greeting line.
const HELLO: &str = "main {\n    print \"Salve, Munde!\"\n}\n";

/// `source` carrying a `text` stdout section holding `stdout`, replacing any it already has.
fn with_stdout(source: &str, stdout: &str) -> String {
    let mut kept = String::new();
    let mut dropping = false;
    for line in source.split_inclusive('\n') {
        if line.starts_with("+++") {
            dropping = line.trim_end() == "+++ text stdout";
        }
        if !dropping {
            kept.push_str(line);
        }
    }
    if !kept.ends_with('\n') {
        kept.push('\n');
    }
    format!("{kept}+++ text stdout\n{stdout}")
}

/// The hello program whose stdout section holds `stdout`.
fn hello_with_stdout(stdout: &str) -> String {
    with_stdout(HELLO, stdout)
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_judges_a_bare_input_by_its_own_sections() {
    let temp = tempfile::tempdir().expect("temporary input directory");
    let input = temp.path().join("input.fab");
    let run = |source: &str| {
        fs::write(&input, source).expect("write input");
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .arg("corpus")
            .args(["--target", "interpreter"])
            .arg(&input)
            .output()
            .expect("run corpus file")
    };

    let pass = run(&hello_with_stdout("Salve, Munde!\n"));
    assert!(
        pass.status.success(),
        "{}",
        String::from_utf8_lossy(&pass.stdout)
    );
    assert_eq!(records(&pass.stdout)[0]["status"], "pass");

    let fail = run(&hello_with_stdout("wrong output\n"));
    assert!(fail.status.success(), "a completed run exits zero");
    assert_eq!(records(&fail.stdout)[0]["reason"], "stdout mismatch");

    // A file with only a stderr section does not look for a stdout oracle anywhere.
    let stderr_only = run(&format!("{HELLO}+++ text stderr\n\n"));
    assert!(
        stderr_only.status.success(),
        "{}",
        String::from_utf8_lossy(&stderr_only.stdout)
    );
    assert_eq!(records(&stderr_only.stdout)[0]["status"], "pass");

    // A file with no sections passes on a clean exit, whatever it prints, and a sidecar beside
    // it is not an oracle.
    fs::write(input.with_extension("expected"), "wrong sidecar\n").expect("write sidecar");
    let unchecked = run(HELLO);
    assert!(
        unchecked.status.success(),
        "{}",
        String::from_utf8_lossy(&unchecked.stdout)
    );
    assert_eq!(records(&unchecked.stdout)[0]["status"], "pass");

    // An exit code other than 0 still fails a case that pins nothing else.
    let trap = run("main {\n    assert false\n}\n");
    assert!(!trap.status.success());
    assert_eq!(records(&trap.stdout)[0]["status"], "fail");
}

#[test]
fn corpus_refuses_the_removed_expected_flag() {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .arg(smoke_case())
        .args(["--expected", "golden.txt"])
        .output()
        .expect("run corpus with the removed flag");
    assert_eq!(
        output.status.code(),
        Some(USAGE),
        "an unknown flag is a usage error"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--expected"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_judges_a_package_directory_by_its_entry_sections() {
    let temp = tempfile::tempdir().expect("temporary package directory");
    let src = temp.path().join("src");
    fs::create_dir(&src).expect("create source directory");
    fs::write(src.join("main.fab"), hello_with_stdout("Salve, Munde!\n"))
        .expect("write entry source");
    fs::write(
        temp.path().join("faber.toml"),
        "[package]\nname = \"corpus-smoke\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write package manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .args(["--target", "interpreter"])
        .arg(temp.path())
        .output()
        .expect("run corpus package");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );

    fs::write(src.join("main.fab"), hello_with_stdout("wrong output\n")).expect("break golden");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .args(["--target", "interpreter"])
        .arg(temp.path())
        .output()
        .expect("run corpus package with a wrong section");
    assert!(!output.status.success());
    assert_eq!(records(&output.stdout)[0]["reason"], "stdout mismatch");
}

/// The valor-conversio behavior cases that must pass on the Cranelift JIT engine.
const VALOR_CONVERSIO_CLIF_JIT_CASES: &[&str] = &[
    "a-boxed-genus-prints-in-declaration-order-and-round-trips",
    "a-boxed-lista-prints-and-round-trips",
    "a-boxed-tabula-prints-and-round-trips",
    "a-boxed-tensor-prints-and-matches-no-type",
    "a-failed-extraction-takes-the-recovery",
    "a-genus-nested-in-composites-is-tagged-and-untagged-throughout",
    "a-tensor-round-trips-through-a-lista-and-a-valor-object",
    "an-extraction-without-recovery-raises",
    "valor-lista-to-lista-numerus-preserves-dynamic-strictness-per-element",
    "valor-tabula-to-tabula-numerus-preserves-dynamic-strictness-per-value",
];

#[cfg(feature = "mir-clif")]
#[test]
fn valor_conversio_cases_pass_on_clif_jit() {
    let suite =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/valor-conversio");
    for case in VALOR_CONVERSIO_CLIF_JIT_CASES {
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["corpus", "--target", "clif-jit"])
            .arg(suite.join(case).join("main.fab"))
            .output()
            .expect("run valor-conversio case");
        assert!(
            output.status.success(),
            "{case}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let rows = records(&output.stdout);
        assert_eq!(
            rows[0]["status"],
            "pass",
            "{case}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}

/// The optional-reassignment regression: a `mut` optional reassigned present → null → present must
/// parse and run on the Cranelift JIT, and its coalesce fallback must print exactly on the null
/// leg (the golden stdout pins that). Tensor copy independence and absent copies are also covered.
#[cfg(feature = "mir-clif")]
#[test]
fn optional_reassignment_cases_pass_on_clif_jit() {
    let suite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/optional");
    for case in [
        "composite-struct-present-absent-fallback",
        "composite-tensor-present-absent-fallback",
        "tensor-copy-independence",
        "scalar-reassignment-fallback",
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["corpus", "--target", "clif-jit", "--device", "cpu"])
            .arg(suite.join(case).join("main.fab"))
            .output()
            .expect("run optional reassignment case");
        assert!(
            output.status.success(),
            "{case}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let rows = records(&output.stdout);
        assert_eq!(
            rows[0]["status"],
            "pass",
            "{case}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The old spelling stays retired: an optional reassignment declared with `var` is refused at
/// parse with E0324 rather than accepted, so re-presenting it after null cannot slip through.
#[cfg(feature = "mir-clif")]
#[test]
fn optional_reassignment_var_is_refused_with_e0324_on_clif_jit() {
    let case = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/optional/var-reassignment-retired/main.fab");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "clif-jit"])
        .arg(&case)
        .output()
        .expect("run retired var case");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "a judged refusal exits zero: {stdout}"
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "refused", "{stdout}");
    let reason = rows[0]["reason"].as_str().unwrap_or("");
    assert!(reason.starts_with("E0324"), "{stdout}");
}

/// The print-call regression (#11234): `print (expr)` now parses as a call on the
/// unbound output word and is refused with E0508, so the behavior cases that
/// printed parenthesized expressions print them through `console.print("§"(...))`
/// from `norma:console` instead. Each must compile and match its stdout golden on
/// the Cranelift JIT.
#[cfg(feature = "mir-clif")]
#[test]
fn paren_print_cases_pass_on_clif_jit() {
    let suite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    for case in [
        "complex/narrow-zero-fill",
        "complex/tensor-optional-formatted-reads",
        "decimal-operands/abs-branch-store",
        "scalar-math/norma-reduced-angle",
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["corpus", "--target", "clif-jit", "--device", "cpu"])
            .arg(suite.join(case).join("main.fab"))
            .output()
            .expect("run migrated print-paren case");
        assert!(
            output.status.success(),
            "{case}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let rows = records(&output.stdout);
        assert_eq!(
            rows[0]["status"],
            "pass",
            "{case}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The edge-swift regression (#7769): this declaration-only check-only case once reached the
/// swift driver entry-less and died on the no-entry trap (exit 70). It now carries an entry, so
/// the swift route must pass as the program's own run — never through the library-shaped lower
/// detour that rescues the runner route.
#[cfg(feature = "hir-swift")]
#[test]
fn scan_via_policy_case_passes_on_swift_as_a_plain_entry_run() {
    let suite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "swift", "--filter", "scan-via-policy"])
        .arg(&suite)
        .output()
        .expect("run scan-via-policy case on swift");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let row = &records(&output.stdout)[0];
    assert_eq!(
        row["case"].as_str().unwrap_or(""),
        "keyword/scan/scan-via-policy-en.fab",
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(
        row["status"],
        "pass",
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    // The verdict came from executing the emitted program (entry present, silent run),
    // not from the check --lower detour that rescues library-shaped refusals.
    assert_eq!(row["phase"], "run", "{row}");
    assert!(row.get("lower_command").is_none(), "{row}");
    assert_eq!(row["exit"], 0, "{row}");
}

/// The edge-c regression: a `norma:` import in a corpus child must reach the C
/// emitter through the corpus route's forwarded library home, never stop at
/// PKG001 in package resolution.
#[cfg(feature = "hir-c")]
#[test]
fn c_corpus_route_resolves_norma_import() {
    // The reference suite as a whole is not loadable here (an unrelated reject
    // case declares no category), so run its norma:text case from a one-case
    // suite: the corpus route, the embedded fallback and the C emit session are
    // the same.
    let reference = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/importa/default-minimal.fab");
    let suite = tempfile::tempdir().expect("temporary suite");
    fs::copy(&reference, suite.path().join("default-minimal.fab")).expect("copy case");
    fs::write(
        suite.path().join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\n",
    )
    .expect("write suite manifest");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "c"])
        .arg(suite.path())
        .output()
        .expect("run importa/default-minimal case on c");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    let row = &records(&output.stdout)[0];
    assert_eq!(
        row["case"].as_str().unwrap_or(""),
        "default-minimal.fab",
        "{stdout}"
    );
    assert_eq!(row["status"], "refused", "{row}");
    assert_eq!(row["refusal"], "not-yet", "{row}");
    assert_eq!(row["phase"], "emit", "{row}");
    let reason = row["reason"].as_str().unwrap_or("");
    assert!(
        reason.starts_with("E1765"),
        "the norma:text import must resolve before C codegen refuses: {row}"
    );
    assert!(
        !reason
            .split_whitespace()
            .any(|token| token.starts_with("E0470") || token.starts_with("E1739")),
        "the corpus route must not leave norma:text unresolved: {row}"
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn corpus_runs_a_package_case_with_its_manifest_args_on_clif_jit() {
    let temp = tempfile::tempdir().expect("temporary package directory");
    let src = temp.path().join("src");
    fs::create_dir(&src).expect("create source directory");
    fs::write(
        src.join("main.fab"),
        "+++ faber\n@ cli { name = \"args-probe\" }\n@ operand { type = int, binding = n }\nmain args argv {\n    print argv.n\n}\n\n+++ text stdout\n7\n",
    )
    .expect("write entry source");
    fs::write(
        temp.path().join("faber.toml"),
        "[package]\nname = \"args-probe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write package manifest");
    fs::write(
        temp.path().join("case.toml"),
        "version = 1\ninput = \".\"\nargs = [\"7\"]\n",
    )
    .expect("write case manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "clif-jit"])
        .arg(temp.path())
        .output()
        .expect("run corpus package");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(
        rows[0]["status"],
        "pass",
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let argv = rows[0]["command"]["argv"].as_array().expect("case argv");
    assert!(
        argv.iter().any(|arg| arg == "7"),
        "the declared argument is forwarded: {argv:?}"
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_rooted_input_uses_its_own_sections_and_original_working_directory() {
    let temp = tempfile::tempdir().expect("temporary rooted suite");
    let suite = temp.path().join("suite");
    let case = suite.join("cases/hello");
    let package_case = suite.join("cases/regio");
    let inputs = temp.path().join("inputs");
    fs::create_dir_all(&case).expect("create case directory");
    fs::create_dir_all(&package_case).expect("create package case directory");
    fs::create_dir_all(&inputs).expect("create input root");
    fs::write(
        inputs.join("main.fab"),
        hello_with_stdout("Salve, Munde!\n"),
    )
    .expect("write input");
    let product_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product");
    fs::write(
        suite.join("corpus.toml"),
        format!(
            "version = 1\ncases_dir = \"cases\"\n\n[roots]\ninput = \"../inputs\"\nproduct = {}\n",
            toml::Value::String(product_root.canonicalize().unwrap().display().to_string())
        ),
    )
    .expect("write suite manifest");
    fs::write(
        case.join("case.toml"),
        "version = 1\nid = \"rooted/hello\"\ninput_root = \"input\"\ninput = \"main.fab\"\n\n[targets.interpreter]\n",
    )
    .expect("write case manifest");
    fs::write(
        package_case.join("case.toml"),
        "version = 1\nid = \"product/regio\"\ninput_root = \"product\"\ninput = \"regio\"\n\n[expect]\ncheck_only = true\n\n[targets.interpreter]\n",
    )
    .expect("write package case manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "interpreter"])
        .arg(&suite)
        .output()
        .expect("run rooted suite");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["case"], "rooted/hello");
    assert_eq!(rows[0]["status"], "pass");
    let expected_cwd = inputs.canonicalize().unwrap();
    assert_eq!(rows[0]["command"]["cwd"].as_str(), expected_cwd.to_str());
    assert_eq!(rows[1]["case"], "product/regio");
    assert_eq!(rows[1]["status"], "pass");
    let expected_package_cwd = product_root.join("regio").canonicalize().unwrap();
    assert_eq!(
        rows[1]["command"]["cwd"].as_str(),
        expected_package_cwd.to_str()
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_allows_check_only_cases_and_target_expectation_overrides() {
    let suite = probe_suite("", "[expect]\nstdout_contains = 'Salve'\n");
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
    fs::write(
        suite.path().join("cases/probe/case.toml"),
        "version = 1\ninput = 'main.fab'\n[expect]\ncheck_only = true\n",
    )
    .expect("check-only oracle");
    assert_eq!(
        records(&run_corpus(suite.path(), "interpreter").stdout)[0]["status"],
        "pass"
    );
    fs::write(
        suite.path().join("cases/probe/case.toml"),
        "version = 1\ninput = 'main.fab'\n[targets.interpreter.expect]\nstdout_contains = 'Salve'\n",
    )
    .expect("obsolete target oracle");
    let error = run_corpus(suite.path(), "interpreter");
    assert_eq!(error.status.code(), Some(78));
    assert!(corpus_error_message(&error).contains("expect"));
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_matches_intentional_nonzero_exit_and_stderr_fragment() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/runtime-trap");
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .expect("write suite manifest");
    let trap = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/functio/failable-call-main-panic.fab");
    fs::copy(trap, case.join("main.fab")).expect("copy runtime trap");
    fs::write(
        case.join("case.toml"),
        "version = 1\nid = \"runtime-trap\"\ninput = \"main.fab\"\n\n[expect]\ncheck_only = true\n\nexit_nonzero = true\nstderr_contains = \"negative input\"\n",
    )
    .expect("write case manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "interpreter"])
        .arg(temp.path())
        .output()
        .expect("run runtime-trap suite");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_reports_mismatched_output_and_accepts_a_matching_oracle() {
    let suite = probe_suite("", "");
    let source = suite.path().join("cases/probe/main.fab");
    fs::write(&source, hello_with_stdout("different output\n")).expect("wrong oracle");
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(
        output.status.code(),
        Some(0),
        "a completed failure is reported, not an invocation error"
    );
    assert_eq!(records(&output.stdout)[0]["status"], "fail");
    assert_eq!(records(&output.stdout)[0]["reason"], "stdout mismatch");
    fs::write(&source, hello_with_stdout("Salve, Munde!\n")).expect("matching oracle");
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
}

#[cfg(feature = "hir-go")]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn corpus_external_target_pins_a_nonzero_exit_without_diagnostics() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/process-failure");
    fs::create_dir_all(&case).expect("create case directory");
    fs::copy(smoke_case(), case.join("main.fab")).expect("copy Faber source");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n\n[targets.go]\nemit = \"go\"\nextension = \"go\"\nrun = [\"sh\", \"-c\", \"exit 1\"]\n",
    )
    .expect("write suite manifest");
    let case_manifest = case.join("case.toml");
    fs::write(
        &case_manifest,
        "version = 1\ninput = \"main.fab\"\n\n[expect]\ncheck_only = true\n\nexit_nonzero = true\n",
    )
    .expect("write case manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "go"])
        .arg(temp.path())
        .output()
        .expect("run suite with pinned process failure");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(records(&output.stdout)[0]["status"], "pass");

    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n\n[targets.go]\nemit = \"go\"\nextension = \"go\"\nrun = [\"sh\", \"-c\", \"exit 0\"]\n",
    )
    .expect("change process outcome");
    let unexpected_pass = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "go"])
        .arg(temp.path())
        .output()
        .expect("run suite after nonzero outcome disappears");
    assert!(unexpected_pass.status.success());
    assert_eq!(
        records(&unexpected_pass.stdout)[0]["reason"],
        "exit mismatch: expected nonzero, got exit code 0: "
    );
}

#[test]
#[ignore = "toolchain test: spawns python3; run with scripta/toolchain-tests"]
fn corpus_external_target_forwards_case_specific_arguments() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/arguments");
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(case.join("main.fab"), hello_with_stdout("left right\n")).expect("write source");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n\n[targets.probe]\nemit = \"faber\"\nextension = \"fab\"\nrun = [\"python3\", \"-c\", \"import sys; print(' '.join(sys.argv[1:]))\"]\n",
    )
    .expect("write suite manifest");
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput = \"main.fab\"\nargs = [\"default\"]\n\n[targets.probe]\nargs = [\"left\", \"right\"]\n",
    )
    .expect("write case manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "probe"])
        .arg(temp.path())
        .output()
        .expect("run external target with target-specific arguments");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["command"]["argv"][3], "left");
    assert_eq!(rows[0]["command"]["argv"][4], "right");
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_rejects_rooted_input_path_traversal() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/escape");
    let inputs = temp.path().join("inputs");
    fs::create_dir_all(&case).expect("create case directory");
    fs::create_dir(&inputs).expect("create input root");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n\n[roots]\ninput = \"inputs\"\n",
    )
    .expect("write suite manifest");
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput_root = \"input\"\ninput = \"../outside.fab\"\n\n[targets.interpreter]\n",
    )
    .expect("write case manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "interpreter"])
        .arg(temp.path())
        .output()
        .expect("run invalid suite");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("case path must stay relative"));
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn corpus_rust_never_runs_a_stale_executable_after_build_failure() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/probe");
    let cargo_target = temp.path().join("cargo-target");
    fs::create_dir_all(&case).expect("create case directory");
    let suite_manifest = temp.path().join("corpus.toml");
    fs::write(
        &suite_manifest,
        format!(
            "version = 1\ncases_dir = \"cases\"\n\n[targets.rust]\nruntime = {}\n",
            toml::Value::String(rust_runtime().display().to_string())
        ),
    )
    .expect("write suite");
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput = \"main.fab\"\n\n[targets.rust]\n",
    )
    .expect("write case");
    // A bounded list needs the runtime library, so an empty runtime cannot build it.
    fs::write(
        case.join("main.fab"),
        with_stdout(
            "main {\n    let _ xs ← [1, 2, 3]\n    print xs.length()\n}\n",
            "3\n",
        ),
    )
    .expect("write source");
    let first = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "rust"])
        .arg(temp.path())
        .env("CARGO_TARGET_DIR", &cargo_target)
        .current_dir(temp.path())
        .output()
        .expect("build first binary");
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stdout)
    );
    let stable = PathBuf::from(
        records(&first.stdout)[0]["command"]["argv"][0]
            .as_str()
            .expect("stable binary path"),
    );
    assert!(stable.is_file());

    let broken_runtime = temp.path().join("broken-runtime");
    fs::create_dir(&broken_runtime).expect("create broken runtime");
    fs::write(broken_runtime.join("Cargo.toml"), "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[lib]\npath = \"lib.rs\"\n")
        .expect("write broken runtime manifest");
    fs::write(broken_runtime.join("lib.rs"), "").expect("write broken runtime");
    fs::write(
        &suite_manifest,
        format!(
            "version = 1\ncases_dir = \"cases\"\n\n[targets.rust]\nruntime = {}\n",
            toml::Value::String(broken_runtime.display().to_string())
        ),
    )
    .expect("switch runtime");
    let broken = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "rust"])
        .arg(temp.path())
        .env("CARGO_TARGET_DIR", &cargo_target)
        .current_dir(temp.path())
        .output()
        .expect("run failing build");
    assert!(broken.status.success());
    let rows = records(&broken.stdout);
    assert_eq!(rows[0]["phase"], "build");
    assert_eq!(rows[0]["status"], "fail");
    assert!(
        rows[0]["reason"]
            .as_str()
            .is_some_and(|reason| reason.contains("no current artifact"))
    );
    assert!(
        stable.is_file(),
        "the old executable remains cached but must not run"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn corpus_rust_replaces_stable_executable_when_emitted_program_changes() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/probe");
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(
        temp.path().join("corpus.toml"),
        format!(
            "version = 1\ncases_dir = \"cases\"\n\n[targets.rust]\nruntime = {}\n",
            toml::Value::String(rust_runtime().display().to_string())
        ),
    )
    .expect("write suite");
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput = \"main.fab\"\n\n[targets.rust]\n",
    )
    .expect("write case");
    fs::write(case.join("main.fab"), hello_with_stdout("Salve, Munde!\n")).expect("write source");
    // Corpus suites can inherit the workspace's shared Cargo target directory. Keep this
    // generated crate private to the test so parallel corpus tests cannot race on its artifact.
    let cargo_target = temp.path().join("cargo-target");
    let first = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "rust"])
        .arg(temp.path())
        .env("CARGO_TARGET_DIR", &cargo_target)
        .output()
        .expect("build first binary");
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stdout)
    );
    assert_eq!(records(&first.stdout)[0]["artifact"]["state"], "installed");

    let source = fs::read_to_string(case.join("main.fab")).expect("read source");
    assert!(source.contains("Salve, Munde!"));
    fs::write(
        case.join("main.fab"),
        source.replace("Salve, Munde!", "Changed output!"),
    )
    .expect("change source and golden together");
    let changed = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "rust"])
        .arg(temp.path())
        .env("CARGO_TARGET_DIR", &cargo_target)
        .output()
        .expect("build changed binary");
    assert!(
        changed.status.success(),
        "{}",
        String::from_utf8_lossy(&changed.stdout)
    );
    let rows = records(&changed.stdout);
    assert_eq!(rows[0]["status"], "pass");
    assert_eq!(rows[0]["artifact"]["cargo_fresh"], false);
    assert_eq!(rows[0]["artifact"]["state"], "updated");
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn corpus_rust_rejects_a_wrong_golden_after_building() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/probe");
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(
        temp.path().join("corpus.toml"),
        format!(
            "version = 1\ncases_dir = \"cases\"\n\n[targets.rust]\nruntime = {}\n",
            toml::Value::String(rust_runtime().display().to_string())
        ),
    )
    .expect("write suite");
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput = \"main.fab\"\n\n[targets.rust]\n",
    )
    .expect("write case");
    fs::write(case.join("main.fab"), hello_with_stdout("wrong output\n")).expect("write source");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "rust"])
        .arg(temp.path())
        .output()
        .expect("run Rust corpus suite");
    assert!(output.status.success());
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["phase"], "run");
    assert_eq!(rows[0]["reason"], "stdout mismatch");
    assert_eq!(rows[1]["build"]["cargo_invocations"], 1);
}

#[cfg(feature = "hir-rust")]
#[test]
fn corpus_rust_known_failure_becoming_green_requires_reclassification() {
    for target in ["rust"] {
        let recipe = match target {
            "rust" | "canonical" => runtime_recipe(target),
            "gpu" => "[targets.gpu]\nmode = 'gpu'\n".to_owned(),
            _ => String::new(),
        };
        let suite = probe_suite(
            &recipe,
            &format!("[targets.{target}]\noutcome = 'known-fail'\nphase = 'emit'\n"),
        );
        let output = run_corpus(suite.path(), target);
        assert_eq!(
            output.status.code(),
            Some(78),
            "{target}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let message = corpus_error_message(&output);
        assert!(
            message.contains("outcome") || message.contains("phase"),
            "{message}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn corpus_rust_reports_a_rejection_as_its_own_outcome() {
    let recipe = format!(
        "\n[targets.rust]\nruntime = {}\n",
        toml::Value::String(rust_runtime().display().to_string())
    );
    let suite = probe_suite(&recipe, "[expect]\ncheck_only = true\n");
    let source = format!("+++ toml\ndiagnostics = [\"E0528\"]\n+++ faber\n{REJECTED}");
    fs::write(suite.path().join("cases/probe/main.fab"), source)
        .expect("case-owned rejection oracle");
    let output = run_corpus(suite.path(), "rust");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "refused");
    assert_eq!(rows[0]["reason"], "E0528");
    let summary = rows.last().expect("summary");
    assert_eq!(summary["refused"], 1);
    assert_eq!(summary["failed"], 0);
    assert!(summary.get("expected_failures").is_none());
    fs::write(
        suite.path().join("cases/probe/main.fab"),
        hello_with_stdout("Salve, Munde!\n"),
    )
    .expect("valid program");
    let output = run_corpus(suite.path(), "rust");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
}

#[cfg(feature = "hir-rust")]
#[test]
fn corpus_canonical_reports_a_rejection_as_its_own_outcome() {
    let recipe = format!(
        "\n[targets.canonical]\nruntime = {}\n",
        toml::Value::String(rust_runtime().display().to_string())
    );
    let suite = probe_suite(&recipe, "[expect]\ncheck_only = true\n");
    let source = format!("+++ toml\ndiagnostics = [\"E0528\"]\n+++ faber\n{REJECTED}");
    fs::write(suite.path().join("cases/probe/main.fab"), source)
        .expect("case-owned rejection oracle");
    let output = run_corpus(suite.path(), "canonical");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "refused");
    assert_eq!(rows[0]["reason"], "E0528");
    let summary = rows.last().expect("summary");
    assert_eq!(summary["refused"], 1);
    assert_eq!(summary["failed"], 0);
    assert!(summary.get("expected_failures").is_none());
    fs::write(
        suite.path().join("cases/probe/main.fab"),
        hello_with_stdout("Salve, Munde!\n"),
    )
    .expect("valid program");
    let output = run_corpus(suite.path(), "canonical");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        records(&output.stdout)[0]["status"],
        "pass",
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn corpus_roundtrip_reports_a_rejection_as_its_own_outcome() {
    let suite = probe_suite(
        "",
        "[expect]\ncheck_only = true\nstderr_contains = 'runtime-only output'\n",
    );
    let source = format!("+++ toml\ndiagnostics = [\"E0528\"]\n+++ faber\n{REJECTED}");
    fs::write(suite.path().join("cases/probe/main.fab"), source)
        .expect("case-owned rejection oracle");
    let output = run_corpus(suite.path(), "roundtrip");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "refused");
    assert_eq!(rows[0]["reason"], "E0528");
    let summary = rows.last().expect("summary");
    assert_eq!(summary["refused"], 1);
    assert_eq!(summary["failed"], 0);
    assert!(summary.get("expected_failures").is_none());
    fs::write(
        suite.path().join("cases/probe/main.fab"),
        hello_with_stdout("Salve, Munde!\n"),
    )
    .expect("valid program");
    let output = run_corpus(suite.path(), "roundtrip");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
}

#[cfg(feature = "hir-faber")]
#[test]
fn corpus_roundtrip_checks_rejection_oracles_on_the_default_target() {
    let suite = probe_suite("", "[expect]\ncheck_only = true\n");
    fs::write(
        suite.path().join("cases/probe/main.fab"),
        include_str!(
            "../../../corpus/reference/reject/itera-filum-return-thread-lowering-pending/return-thread-lowering-pending.fab"
        ),
    )
    .expect("write target-specific rejection case");

    let output = run_corpus(suite.path(), "roundtrip");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "refused");
    assert_eq!(rows[0]["reason"], "E1037");
    let summary = rows.last().expect("summary");
    assert_eq!(summary["refused"], 1);
    assert_eq!(summary["failed"], 0);
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_known_failure_becoming_green_requires_reclassification() {
    for target in ["interpreter"] {
        let recipe = match target {
            "rust" | "canonical" => runtime_recipe(target),
            "gpu" => "[targets.gpu]\nmode = 'gpu'\n".to_owned(),
            _ => String::new(),
        };
        let suite = probe_suite(
            &recipe,
            &format!("[targets.{target}]\noutcome = 'known-fail'\nphase = 'run'\n"),
        );
        let output = run_corpus(suite.path(), target);
        assert_eq!(
            output.status.code(),
            Some(78),
            "{target}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let message = corpus_error_message(&output);
        assert!(
            message.contains("outcome") || message.contains("phase"),
            "{message}"
        );
    }
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_runner_reports_a_rejection_as_its_own_outcome() {
    let suite = probe_suite("", "[expect]\ncheck_only = true\n");
    let source = format!("+++ toml\ndiagnostics = [\"E0528\"]\n+++ faber\n{REJECTED}");
    fs::write(suite.path().join("cases/probe/main.fab"), source)
        .expect("case-owned rejection oracle");
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "refused");
    assert_eq!(rows[0]["reason"], "E0528");
    let summary = rows.last().expect("summary");
    assert_eq!(summary["refused"], 1);
    assert_eq!(summary["failed"], 0);
    assert!(summary.get("expected_failures").is_none());
    fs::write(
        suite.path().join("cases/probe/main.fab"),
        hello_with_stdout("Salve, Munde!\n"),
    )
    .expect("valid program");
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_cases_need_no_target_classification() {
    let suite = probe_suite("", "[expect]\ncheck_only = true\n");
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(records(&output.stdout)[0]["status"], "pass");
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn corpus_external_recipe_builds_and_checks_the_program_sections() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases").join("probe");
    fs::create_dir_all(&case).expect("create case directory");
    let cargo_manifest = format!(
        r#"[package]
name = "native-probe"
version = "0.0.0"
edition = "2024"

[[bin]]
name = "native-probe"
path = "main.rs"

[dependencies]
faber = {{ path = "{}" }}
"#,
        rust_runtime().display()
    );
    let cargo_manifest = serde_json::to_string(&cargo_manifest).expect("encode Cargo manifest");
    let suite_manifest = format!(
        r#"version = 1
cases_dir = "cases"

[targets.native]
runtime = "{}"
emit = "rust"
extension = "rs"
files = {{ "Cargo.toml" = {cargo_manifest} }}
build = ["cargo", "build", "--manifest-path", "{{case_dir}}/Cargo.toml", "--target-dir", "{{workspace}}/target"]
run = ["{{workspace}}/target/debug/native-probe"]
"#,
        rust_runtime().display()
    );
    fs::write(temp.path().join("corpus.toml"), suite_manifest).expect("write suite");
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput = \"main.fab\"\n\n[targets.native]\n",
    )
    .expect("write case");
    fs::write(case.join("main.fab"), hello_with_stdout("Salve, Munde!\n")).expect("write source");
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["corpus", "--target", "native"])
            .arg(temp.path())
            .output()
            .expect("run native corpus recipe")
    };
    let pass = run();
    assert!(
        pass.status.success(),
        "{}",
        String::from_utf8_lossy(&pass.stdout)
    );
    let pass_rows = records(&pass.stdout);
    assert_eq!(pass_rows[0]["status"], "pass");
    assert_eq!(pass_rows[0]["phase"], "run");
    assert_eq!(pass_rows[1]["passed"], 1);

    fs::write(case.join("main.fab"), hello_with_stdout("wrong output\n"))
        .expect("write wrong golden");
    let mismatch = run();
    assert!(
        mismatch.status.success(),
        "a completed mismatch is a failing row"
    );
    assert_eq!(records(&mismatch.stdout)[0]["reason"], "stdout mismatch");
}

/// A rooted case whose input is a package directory: `faber build` owns emission
/// and linking, so the file-shaped emit and the recipe build step must not run.
#[cfg(feature = "hir-go")]
#[test]
#[ignore = "requires a go toolchain on PATH; manual external-recipe proof"]
fn corpus_external_recipe_builds_a_package_directory_checked_by_its_entry_sections() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases").join("package");
    let package = temp.path().join("inputs").join("probe");
    fs::create_dir_all(&case).expect("create case directory");
    fs::create_dir_all(package.join("src")).expect("create package source directory");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\ntarget = \"go\"\nkind = \"bin\"\n",
    )
    .expect("write package manifest");
    fs::write(
        package.join("src/main.fab"),
        with_stdout("main {\n    print \"package ok\"\n}\n", "package ok\n"),
    )
    .expect("write package source");
    fs::write(
        case.join("case.toml"),
        "version = 1\nid = \"package\"\ninput_root = \"input\"\ninput = \"probe\"\n\n[targets.go]\n",
    )
    .expect("write case");
    // The build recipe names a source that cannot exist: a package case must skip it.
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n\n[roots]\ninput = \"inputs\"\n\n[targets.go]\nemit = \"go\"\nextension = \"go\"\nbuild = [\"go\", \"build\", \"-o\", \"{artifact}\", \"absent-source.go\"]\nrun = [\"{artifact}\"]\n",
    )
    .expect("write suite");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "go"])
        .arg(temp.path())
        .output()
        .expect("run package corpus recipe");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "pass");
    assert_eq!(rows[0]["phase"], "run");
    assert_eq!(rows[0]["emit_command"]["argv"][1], "build");
    assert!(rows[0]["build_command"].is_null());
    assert_eq!(rows[1]["passed"], 1);
}

/// A one-case suite whose case lists `case_extra` and whose source is the smoke case.
fn probe_suite(suite_extra: &str, case_extra: &str) -> tempfile::TempDir {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/probe");
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(
        temp.path().join("corpus.toml"),
        format!("version = 1\ncases_dir = \"cases\"\n{suite_extra}"),
    )
    .expect("write suite manifest");
    fs::write(case.join("main.fab"), HELLO).expect("write source");
    fs::write(
        case.join("case.toml"),
        format!("version = 1\ninput = \"main.fab\"\n{case_extra}"),
    )
    .expect("write case manifest");
    // Loader-only probes use a stand-in runtime crate; execution probes supply a real runtime
    // through their recipe. Keep this manifest valid so loading reaches the selected target.
    fs::create_dir(temp.path().join("runtime")).expect("create stand-in runtime");
    fs::create_dir(temp.path().join("runtime/src")).expect("create runtime source directory");
    fs::write(
        temp.path().join("runtime/Cargo.toml"),
        "[package]\nname = \"corpus-test-runtime\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("write stand-in runtime manifest");
    fs::write(temp.path().join("runtime/src/lib.rs"), "").expect("write runtime source");
    temp
}

fn run_corpus(suite: &std::path::Path, target: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", target])
        .arg(suite)
        .output()
        .expect("run corpus suite")
}

fn runtime_recipe(target: &str) -> String {
    format!("\n[targets.{target}]\nruntime = \"runtime\"\n")
}

#[cfg(feature = "hir-rust")]
#[test]
fn canonical_nullable_list_type_test_executes_formatted_rust_and_checks_stdout() {
    let recipe = format!(
        "\n[targets.canonical]\nruntime = {}\n",
        toml::Value::String(rust_runtime().display().to_string())
    );
    let suite = probe_suite(&recipe, "");
    let case = suite.path().join("cases/probe");
    let regression = include_str!(
        "../../../corpus/reference/concept/nullable-list-type-test/nullable-list-type-test.fab"
    );
    fs::write(
        case.join("main.fab"),
        with_stdout(regression, "false\ntrue\n"),
    )
    .expect("write nullable-list regression");

    let passed = run_corpus(suite.path(), "canonical");
    assert!(
        passed.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&passed.stdout),
        String::from_utf8_lossy(&passed.stderr)
    );
    let rows = records(&passed.stdout);
    assert_eq!(rows[0]["phase"], "run");
    assert_eq!(rows[0]["status"], "pass");
    assert_eq!(rows[0]["build"]["exit"], 0);
    assert_eq!(rows[0]["exit"], 0);
    assert_eq!(rows.last().expect("summary")["passed"], 1);

    // Lint and compilation still succeed: only execution can reject this wrong golden.
    fs::write(
        case.join("main.fab"),
        with_stdout(regression, "false\nfalse\n"),
    )
    .expect("wrong golden");
    let failed = run_corpus(suite.path(), "canonical");
    assert!(failed.status.success());
    let rows = records(&failed.stdout);
    assert_eq!(rows[0]["phase"], "run");
    assert_eq!(rows[0]["reason"], "stdout mismatch");
    assert_eq!(rows.last().expect("summary")["failed"], 1);

    // Canonical always judges the program oracle, not merely formatting and lint.
    let again = run_corpus(suite.path(), "canonical");
    assert_eq!(again.status.code(), Some(0));
    assert_eq!(records(&again.stdout)[0]["status"], "fail");
    assert_eq!(records(&again.stdout)[0]["phase"], "run");
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_loader_rejects_all_retired_target_outcome_fields() {
    for field in [
        "outcome = 'known-fail'",
        "outcome = 'rejects'",
        "outcome = 'pass'",
        "outcome = 'not-applicable'",
        "phase = 'run'",
        "failure_kind = 'timeout'",
        "diagnostic_contains = 'E0528'",
        "known_fail_why = 'compiler gap'",
        "known_fail_why = ''",
        "observed_exit = 1",
    ] {
        let suite = probe_suite("", &format!("[targets.interpreter]\n{field}\n"));
        let output = run_corpus(suite.path(), "interpreter");
        assert_eq!(output.status.code(), Some(78), "{field}");
        assert!(
            corpus_error_message(&output).contains(field.split(' ').next().expect("field name")),
            "{field}"
        );
    }
}

#[cfg(feature = "hir-go")]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn corpus_external_target_pins_a_wrong_exit_status() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/ignored-exit");
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(case.join("main.fab"), HELLO).expect("write Faber source");
    let suite = |run: &str| {
        format!(
            "version = 1\ncases_dir = \"cases\"\n\n[targets.go]\nemit = \"go\"\nextension = \"go\"\nrun = [\"sh\", \"-c\", \"{run}\"]\n"
        )
    };
    fs::write(temp.path().join("corpus.toml"), suite("exit 0")).expect("write suite manifest");
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput = \"main.fab\"\n\n[expect]\ncheck_only = true\n\nexit = 3\n",
    )
    .expect("write case manifest");

    // The program should end with 3 and ends with 0: the pin holds.
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "go"])
        .arg(temp.path())
        .output()
        .expect("run suite with pinned wrong exit");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(records(&output.stdout)[0]["status"], "fail");

    // The program now ends with 3: the pin is stale.
    fs::write(temp.path().join("corpus.toml"), suite("exit 3")).expect("fix the exit");
    let unexpected = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "go"])
        .arg(temp.path())
        .output()
        .expect("run suite after the exit is fixed");
    assert!(unexpected.status.success());
    assert_eq!(records(&unexpected.stdout)[0]["status"], "pass");

    // The pin names a nonzero expected exit: without one it is refused.
    fs::write(
        case.join("case.toml"),
        "version = 1\ninput = \"main.fab\"\n\n[expect]\ncheck_only = true\n\n[targets.go]\noutcome = \"known-fail\"\nphase = \"run\"\nfailure_kind = \"exit-mismatch\"\n",
    )
    .expect("write case manifest without an exit");
    let refused = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "go"])
        .arg(temp.path())
        .output()
        .expect("run suite with an exit-mismatch pin that names no exit");
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stdout).contains("outcome"),
        "{}",
        String::from_utf8_lossy(&refused.stdout)
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_rejects_pins_the_target_cannot_judge_instead_of_panicking() {
    let targets = [
        "interpreter",
        "clif-jit",
        "roundtrip",
        "gpu",
        "rust",
        "canonical",
    ];
    for target in targets {
        let recipe = match target {
            "rust" | "canonical" => runtime_recipe(target),
            "gpu" => "[targets.gpu]\nmode = 'gpu'\n".to_owned(),
            _ => String::new(),
        };
        let suite = probe_suite(
            &recipe,
            &format!("[targets.{target}]\noutcome = 'known-fail'\nphase = 'run'\n"),
        );
        let output = run_corpus(suite.path(), target);
        assert_eq!(
            output.status.code(),
            Some(78),
            "{target}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let message = corpus_error_message(&output);
        assert!(
            message.contains("outcome") || message.contains("phase"),
            "{message}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn corpus_rust_and_canonical_emit_known_failure_cannot_hide_an_unexpected_pass() {
    for target in ["rust", "canonical"] {
        let recipe = match target {
            "rust" | "canonical" => runtime_recipe(target),
            "gpu" => "[targets.gpu]\nmode = 'gpu'\n".to_owned(),
            _ => String::new(),
        };
        let suite = probe_suite(
            &recipe,
            &format!("[targets.{target}]\noutcome = 'known-fail'\nphase = 'emit'\n"),
        );
        let output = run_corpus(suite.path(), target);
        assert_eq!(
            output.status.code(),
            Some(78),
            "{target}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let message = corpus_error_message(&output);
        assert!(
            message.contains("outcome") || message.contains("phase"),
            "{message}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn corpus_rust_and_canonical_emit_pass_without_a_diagnostic_fragment() {
    for target in ["rust", "canonical"] {
        let recipe = match target {
            "rust" | "canonical" => runtime_recipe(target),
            "gpu" => "[targets.gpu]\nmode = 'gpu'\n".to_owned(),
            _ => String::new(),
        };
        let suite = probe_suite(
            &recipe,
            &format!("[targets.{target}]\noutcome = 'pass'\nphase = 'emit'\n"),
        );
        let output = run_corpus(suite.path(), target);
        assert_eq!(
            output.status.code(),
            Some(78),
            "{target}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let message = corpus_error_message(&output);
        assert!(
            message.contains("outcome") || message.contains("phase"),
            "{message}"
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn corpus_times_out_a_hanging_case_and_kills_its_descendants() {
    let suite_extra = "\n[targets.probe]\nemit = \"faber\"\nextension = \"fab\"\nrun = [\"sh\", \"-c\", \"sleep 40 & echo $! > {case_dir}/child.pid; wait\"]\n";
    let suite = probe_suite(
        suite_extra,
        "\n[expect]\ncheck_only = true\n\n[targets.probe]\ntimeout_secs = 1\n",
    );
    let started = std::time::Instant::now();
    let output = run_corpus(suite.path(), "probe");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(30),
        "the hanging case must be cut off by its bound"
    );
    assert!(
        output.status.success(),
        "a completed timeout is a failing row"
    );
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "fail");
    assert_eq!(rows[0]["phase"], "run");
    assert!(
        rows[0]["reason"]
            .as_str()
            .is_some_and(|reason| reason.contains("timeout") && reason.contains("1s")),
        "{}",
        rows[0]["reason"]
    );

    let pid =
        fs::read_to_string(corpus_cache_workspace(suite.path()).join("probe/case_0000/child.pid"))
            .expect("the hanging case recorded its child")
            .trim()
            .to_owned();
    let alive = || {
        Command::new("sh")
            .args(["-c", "kill -0 \"$1\"", "sh", &pid])
            .output()
            .expect("probe child")
            .status
            .success()
    };
    for _ in 0..40 {
        if !alive() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(!alive(), "the timed-out case's descendant must be killed");
}

#[cfg(feature = "interpreter")]
#[cfg(feature = "hir-rust")]
#[test]
fn corpus_does_not_report_an_all_inapplicable_run_as_green() {
    for target in ["interpreter"] {
        let recipe = match target {
            "rust" | "canonical" => runtime_recipe(target),
            "gpu" => "[targets.gpu]\nmode = 'gpu'\n".to_owned(),
            _ => String::new(),
        };
        let suite = probe_suite(
            &recipe,
            &format!("[targets.{target}]\noutcome = 'not-applicable'\nphase = 'run'\n"),
        );
        let output = run_corpus(suite.path(), target);
        assert_eq!(
            output.status.code(),
            Some(78),
            "{target}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let message = corpus_error_message(&output);
        assert!(
            message.contains("outcome") || message.contains("phase"),
            "{message}"
        );
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn corpus_roundtrip_accepts_a_group_declared_all_inapplicable_product_suite() {
    let suite = probe_suite(
        "group = 'product'\n[expectations.product.roundtrip]\noutcome = 'not-applicable'\nreason = 'product input'\n",
        "[expect]\ncheck_only = true\n",
    );
    let all_noop = run_corpus(suite.path(), "roundtrip");
    assert_eq!(all_noop.status.code(), Some(0), "{all_noop:?}");
    let noop_rows = records(&all_noop.stdout);
    assert_eq!(noop_rows[0]["status"], "not-applicable");
    assert_eq!(noop_rows[1]["status"], "pass");
    assert_eq!(noop_rows[1]["not_applicable"], 1);
    assert_eq!(noop_rows[1]["passed"], 0);

    let control = suite.path().join("cases/control");
    fs::create_dir_all(&control).expect("create control case");
    fs::write(control.join("main.fab"), HELLO).expect("write standalone source");
    fs::write(
        control.join("case.toml"),
        "version = 1\ngroup = 'standalone'\ninput = 'main.fab'\n",
    )
    .expect("write control manifest");

    let output = run_corpus(suite.path(), "roundtrip");
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let rows = records(&output.stdout);
    let product = rows
        .iter()
        .find(|row| row["case"] == "probe")
        .expect("product-group row");
    let control = rows
        .iter()
        .find(|row| row["case"] == "control")
        .expect("standalone control row");
    assert_eq!(product["status"], "not-applicable");
    assert_eq!(control["status"], "pass");
    let summary = rows.last().expect("summary");
    assert_eq!(summary["status"], "pass");
    assert_eq!(summary["not_applicable"], 1);
    assert_eq!(summary["passed"], 1);
}

/// A runner-only suite case with no output assertions, for filter tests.
fn check_only_case(suite: &std::path::Path, name: &str) {
    let case = suite.join("cases").join(name);
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(case.join("main.fab"), HELLO).expect("write source");
    fs::write(
        case.join("case.toml"),
        format!(
            "version = 1\nid = \"{name}\"\ninput = \"main.fab\"\n\n[expect]\ncheck_only = true\n\n[targets.interpreter]\n"
        ),
    )
    .expect("write case manifest");
}

fn corpus_error_message(output: &std::process::Output) -> String {
    records(&output.stdout)[0]["message"]
        .as_str()
        .expect("corpus error message")
        .to_owned()
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_filter_selects_matching_cases() {
    let temp = tempfile::tempdir().expect("temporary suite");
    check_only_case(temp.path(), "alpha");
    check_only_case(temp.path(), "beta");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .expect("write suite manifest");

    let filtered = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "interpreter", "--filter", "alpha"])
        .arg(temp.path())
        .output()
        .expect("run filtered suite");
    assert!(
        filtered.status.success(),
        "{}",
        String::from_utf8_lossy(&filtered.stdout)
    );
    let rows = records(&filtered.stdout);
    assert_eq!(rows[0]["case"], "alpha");
    let summary = rows.last().expect("summary");
    assert_eq!(summary["cases"], 1);
    assert_eq!(summary["passed"], 1);

    let none = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args([
            "corpus",
            "--target",
            "interpreter",
            "--filter",
            "zzz-no-such-case",
        ])
        .arg(temp.path())
        .output()
        .expect("run non-matching filter");
    assert!(!none.status.success(), "a non-matching filter must fail");
    assert!(corpus_error_message(&none).contains("no cases match"));

    let single = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--filter", "alpha"])
        .arg(smoke_case())
        .output()
        .expect("run filter on a single input");
    assert!(
        !single.status.success(),
        "--filter must reject a single input"
    );
    assert!(corpus_error_message(&single).contains("--filter applies only to a suite"));
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_embedded_only_ignores_library_home_env() {
    let temp = tempfile::tempdir().expect("temporary suite");
    check_only_case(temp.path(), "smoke");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\nembedded_only = true\n",
    )
    .expect("write suite manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "interpreter"])
        .arg(temp.path())
        .env("FABER_LIBRARY_HOME", "/nonexistent-faber-library-home")
        .output()
        .expect("run embedded-only suite under a library home");
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = records(&output.stdout);
    let summary = rows.last().expect("summary");
    assert_eq!(summary["status"], "pass");
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn corpus_embedded_only_rust_builds_against_materialized_runtime() {
    let temp = tempfile::tempdir().expect("temporary suite");
    let case = temp.path().join("cases/smoke");
    fs::create_dir_all(&case).expect("create case directory");
    fs::write(case.join("main.fab"), hello_with_stdout("Salve, Munde!\n")).expect("write source");
    fs::write(
        case.join("case.toml"),
        "version = 1\nid = \"smoke\"\ninput = \"main.fab\"\n\n[targets.rust]\n",
    )
    .expect("write case manifest");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\nembedded_only = true\n\n[targets.rust]\n",
    )
    .expect("write suite manifest");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "rust"])
        .arg(temp.path())
        .output()
        .expect("run embedded-only Rust suite");
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = records(&output.stdout);
    let summary = rows.last().expect("summary");
    assert_eq!(summary["target"], "rust");
    assert_eq!(summary["passed"], 1);
    assert_eq!(summary["failed"], 0);
}

/// A suite with one runner-passing case and a `go` external recipe, so the
/// `runner` target and a named external target are both selectable.
fn exit_class_suite() -> tempfile::TempDir {
    let temp = tempfile::tempdir().expect("temporary suite");
    check_only_case(temp.path(), "alpha");
    fs::write(
        temp.path().join("cases/alpha/case.toml"),
        "version = 1\nid = \"alpha\"\ninput = \"main.fab\"\n\n[expect]\ncheck_only = true\n\n[targets.interpreter]\n\n[targets.go]\n\n[targets.fab]\n",
    )
    .expect("write case manifest");
    fs::write(
        temp.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n\n[targets.go]\nemit = \"go\"\nextension = \"go\"\nrun = [\"sh\", \"-c\", \"exit 0\"]\n\n[targets.fab]\nemit = \"faber\"\nextension = \"fab\"\nrun = [\"sh\", \"-c\", \"exit 0\"]\n",
    )
    .expect("write suite manifest");
    temp
}

/// The Faber-cache workspace `faber corpus` uses for a suite outside the Git
/// checkout: the suite's canonical path, mirrored under the cache. The CLI
/// canonicalizes the suite first, so a temporary directory reached through a
/// symlink (macOS `/var` → `/private/var`) lands under its real path; building
/// the path from the uncanonical name would miss the workspace there.
fn corpus_cache_workspace(suite: &Path) -> PathBuf {
    let canonical = suite.canonicalize().expect("canonical suite path");
    let relative: PathBuf = canonical
        .components()
        .filter_map(|component| match component {
            std::path::Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect();
    faber_cli::package::cache_dir()
        .join("corpus")
        .join(relative)
}

fn block_corpus_workspace(suite: &Path, target: &str) {
    let lane = corpus_cache_workspace(suite).join(target);
    fs::create_dir_all(lane.parent().expect("lane has workspace parent"))
        .expect("create workspace parent");
    fs::write(lane, "not a directory").expect("block cached lane workspace");
}

/// Run `faber corpus` with `args` and return the exit status and the parsed
/// JSON-lines stdout (every line must parse: a failure keeps the stream valid).
fn corpus_exit(args: &[&str], input: &std::path::Path) -> (Option<i32>, Vec<serde_json::Value>) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .args(args)
        .arg(input)
        .output()
        .expect("run corpus");
    (output.status.code(), records(&output.stdout))
}

const USAGE: i32 = 64;
const NO_INPUT: i32 = 66;
const CANT_CREATE: i32 = 73;
const CONFIG: i32 = 78;

#[cfg(feature = "interpreter")]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn corpus_invocation_and_config_exit_classes() {
    let suite = exit_class_suite();

    // A target the suite has no recipe for is a bad invocation of a valid suite.
    let (code, rows) = corpus_exit(&["--target", "nosuch"], suite.path());
    assert_eq!(code, Some(USAGE), "{rows:?}");
    assert_eq!(rows[0]["type"], "error");
    // A non-matching filter, and a suite-only option on a single input.
    let (code, _) = corpus_exit(
        &["--target", "interpreter", "--filter", "zzz"],
        suite.path(),
    );
    assert_eq!(code, Some(USAGE));
    let (code, _) = corpus_exit(&["--filter", "alpha"], &smoke_case());
    assert_eq!(code, Some(USAGE));
    // A valid suite and target still exit 0. The `go` recipe needs the go
    // leaf, so builds without it (the public cut) prove the same exit class
    // with the `fab` recipe, whose `emit = "faber"` every build serves.
    let (code, _) = corpus_exit(&["--target", "fab"], suite.path());
    assert_eq!(code, Some(0), "a valid suite and target still exit 0");
    #[cfg(feature = "hir-go")]
    {
        let (code, _) = corpus_exit(&["--target", "go"], suite.path());
        assert_eq!(code, Some(0), "a valid suite and target still exit 0");
    }

    // A failed expectation is an outcome, not a configuration error: still 1.
    let failing = tempfile::tempdir().expect("temporary suite");
    check_only_case(failing.path(), "alpha");
    fs::write(
        failing.path().join("cases/alpha/case.toml"),
        "version = 1\nid = \"alpha\"\ninput = \"main.fab\"\n\n[expect]\nstdout_contains = \"no-such-text\"\n\n[targets.interpreter]\n",
    )
    .expect("rewrite case manifest");
    fs::write(
        failing.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .expect("write suite manifest");
    let (code, rows) = corpus_exit(&["--target", "interpreter"], failing.path());
    assert_eq!(code, Some(0), "{rows:?}");
    assert_eq!(rows.last().expect("summary")["status"], "fail");

    // A bad corpus.toml or case.toml, or a version it does not support.
    let bad = exit_class_suite();
    fs::write(bad.path().join("corpus.toml"), "version = [\n").expect("break toml");
    let (code, rows) = corpus_exit(&["--target", "interpreter"], bad.path());
    // Not a suite (no readable corpus.toml table), so it is judged as a single
    // input only when corpus.toml is absent; a present-but-invalid one is 78.
    assert_eq!(code, Some(CONFIG), "{rows:?}");
    fs::write(
        bad.path().join("corpus.toml"),
        "version = 9\ncases_dir = \"cases\"\n",
    )
    .expect("break version");
    let (code, _) = corpus_exit(&["--target", "interpreter"], bad.path());
    assert_eq!(code, Some(CONFIG));
    fs::write(
        bad.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"no-such-cases\"\n",
    )
    .expect("break cases dir");
    let (code, _) = corpus_exit(&["--target", "interpreter"], bad.path());
    assert_eq!(code, Some(CONFIG));
    fs::write(
        bad.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .expect("restore suite");
    fs::write(bad.path().join("cases/alpha/case.toml"), "version = [\n").expect("break case");
    let (code, _) = corpus_exit(&["--target", "interpreter"], bad.path());
    assert_eq!(code, Some(CONFIG));

    // A declared external recipe with a missing required field.
    let recipe = exit_class_suite();
    fs::write(
        recipe.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n\n[targets.go]\nextension = \"go\"\n",
    )
    .expect("write incomplete recipe");
    let (code, _) = corpus_exit(&["--target", "go"], recipe.path());
    assert_eq!(code, Some(CONFIG));

    // A missing input.
    let missing = suite.path().join("no-such-input.fab");
    let (code, rows) = corpus_exit(&["--target", "interpreter"], &missing);
    assert_eq!(code, Some(NO_INPUT), "{rows:?}");
}

#[cfg(not(feature = "hir-rust"))]
#[test]
fn corpus_target_missing_from_the_build_exits_69() {
    // A valid recipe ensures the suite loads before each build's target gate refuses execution.
    // `canonical` is a corpus alias for `rust`, so both go through the HirRust build gate.
    for target in ["rust", "canonical"] {
        let suite = probe_suite(
            &runtime_recipe(target),
            &format!("[expect]\ncheck_only = true\n\n[targets.{target}]\n"),
        );
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["corpus", "--target", target])
            .arg(suite.path())
            .output()
            .expect("run corpus");
        assert_eq!(output.status.code(), Some(69), "{target}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let identity = "E1746";
        assert!(
            stderr.contains(identity),
            "{target}: expected diagnostic identity {identity}, got {stderr}"
        );
    }
}

#[cfg(feature = "interpreter")]
#[cfg(feature = "hir-go")]
#[test]
fn corpus_write_failures_exit_73() {
    // The suite lives outside the Git checkout, so its lane workspace is under the Faber cache.
    // Block that exact path; a `target` entry in the suite itself no longer intercepts writes.
    let suite = exit_class_suite();
    block_corpus_workspace(suite.path(), "go");
    let (code, rows) = corpus_exit(&["--target", "go"], suite.path());
    assert_eq!(code, Some(CANT_CREATE), "{rows:?}");
    assert_eq!(rows.last().expect("error row")["type"], "error");

    // The runner target stages nothing, so the same suite still runs.
    let (code, rows) = corpus_exit(&["--target", "interpreter"], suite.path());
    assert_eq!(code, Some(0), "{rows:?}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn corpus_rust_workspace_write_failure_exits_73() {
    let suite = probe_suite(
        &runtime_recipe("rust"),
        "[expect]\ncheck_only = true\n\n[targets.rust]\n",
    );
    block_corpus_workspace(suite.path(), "rust");
    let (code, rows) = corpus_exit(&["--target", "rust"], suite.path());
    assert_eq!(code, Some(CANT_CREATE), "{rows:?}");
    assert_eq!(rows.last().expect("error row")["type"], "error");
}

/// A three-case runner suite: `cases/{a,b,c}` with the given `corpus.toml` extras
/// and per-case manifest extras (`category`/`domain` lines).
fn selection_suite(suite_extra: &str, tags: [&str; 3]) -> tempfile::TempDir {
    let temp = tempfile::tempdir().expect("temporary suite");
    fs::write(
        temp.path().join("corpus.toml"),
        format!("version = 1\ncases_dir = \"cases\"\n{suite_extra}"),
    )
    .expect("write suite manifest");
    for (name, tag) in ["a", "b", "c"].into_iter().zip(tags) {
        let case = temp.path().join("cases").join(name);
        fs::create_dir_all(&case).expect("create case directory");
        fs::copy(smoke_case(), case.join("main.fab")).expect("copy source");
        fs::write(
            case.join("case.toml"),
            format!(
                "version = 1\ngroup = \"check\"\ninput = \"main.fab\"\n{tag}\n[expect]\ncheck_only = true\n"
            ),
        )
        .expect("write case manifest");
    }
    temp
}

fn tagged_selection_suite() -> tempfile::TempDir {
    selection_suite(
        "\n[domains]\nd1 = [\"alpha\", \"beta\"]\nd2 = [\"gamma\"]\n",
        [
            "category = \"alpha\"\n",
            "category = \"beta\"\ndomain = \"d1\"\n",
            "category = \"gamma\"\n",
        ],
    )
}

/// Run the suite with selector arguments; the status and the ids of the cases it ran.
fn selected(suite: &std::path::Path, selectors: &[&str]) -> (Option<i32>, Vec<String>) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "interpreter"])
        .args(selectors)
        .arg(suite)
        .output()
        .expect("run corpus selection");
    let mut ids: Vec<String> = records(&output.stdout)
        .iter()
        .filter(|row| row["type"] == "case")
        .map(|row| row["case"].as_str().expect("case id").to_owned())
        .collect();
    ids.sort();
    (output.status.code(), ids)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

#[test]
fn corpus_selection_cli_selectors_union_and_every_domain_selects_the_suite() {
    let suite = tagged_selection_suite();
    let path = suite.path();
    assert_eq!(selected(path, &[]), (Some(0), strings(&["a", "b", "c"])));
    assert_eq!(
        selected(path, &["--domain", "d1"]),
        (Some(0), strings(&["a", "b"]))
    );
    assert_eq!(
        selected(path, &["--domain", "d2", "--case", "a"]),
        (Some(0), strings(&["a", "c"]))
    );
    assert_eq!(
        selected(path, &["--category", "beta,gamma"]),
        (Some(0), strings(&["b", "c"]))
    );
    assert_eq!(
        selected(path, &["--filter", "c", "--category", "alpha"]),
        (Some(0), strings(&["a", "c"]))
    );
    assert_eq!(
        selected(path, &["--domain", "d1,d2"]),
        (Some(0), strings(&["a", "b", "c"]))
    );
}

#[test]
fn corpus_selection_cli_refuses_unknown_names_with_the_usage_status() {
    let suite = tagged_selection_suite();
    let path = suite.path();
    for selectors in [
        ["--case", "a,zzz"],
        ["--domain", "zzz"],
        ["--category", "zzz"],
    ] {
        assert_eq!(selected(path, &selectors), (Some(64), Vec::new()));
    }
}

#[test]
fn corpus_selection_cli_domain_and_category_need_a_domain_table() {
    let suite = selection_suite("", ["", "", ""]);
    let path = suite.path();
    assert_eq!(selected(path, &["--domain", "d1"]), (Some(64), Vec::new()));
    assert_eq!(
        selected(path, &["--category", "alpha"]),
        (Some(64), Vec::new())
    );
    assert_eq!(
        selected(path, &["--case", "b", "--filter", "c"]),
        (Some(0), strings(&["b", "c"]))
    );
}

#[test]
fn corpus_selection_cli_loader_rejects_tags_outside_the_partition() {
    let untagged = selection_suite(
        "\n[domains]\nd1 = [\"alpha\"]\n",
        [
            "category = \"alpha\"\n",
            "category = \"alpha\"\n",
            "category = \"beta\"\n",
        ],
    );
    assert_eq!(selected(untagged.path(), &[]).0, Some(78));
    let disagreeing = selection_suite(
        "\n[domains]\nd1 = [\"alpha\"]\nd2 = [\"beta\"]\n",
        [
            "category = \"alpha\"\n",
            "category = \"alpha\"\ndomain = \"d2\"\n",
            "category = \"beta\"\n",
        ],
    );
    assert_eq!(selected(disagreeing.path(), &[]).0, Some(78));
}

/// A suite whose cases directory holds the given `(relative path, contents)` files.
fn file_suite(suite_extra: &str, files: &[(&str, &str)]) -> tempfile::TempDir {
    let temp = tempfile::tempdir().expect("temporary suite");
    fs::write(
        temp.path().join("corpus.toml"),
        format!("version = 1\ncases_dir = \"cases\"\n{suite_extra}"),
    )
    .expect("write suite manifest");
    for (path, contents) in files {
        let file = temp.path().join("cases").join(path);
        fs::create_dir_all(file.parent().expect("parent")).expect("create case directory");
        fs::write(file, contents).expect("write case file");
    }
    temp
}

/// A single-file case body that the checker refuses with `SEM002:unknown_type`.
const REJECTED: &str = "main {\n    let linf prefixed ← 1\n    print prefixed\n}\n";

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_runs_single_file_cases_beside_directory_cases() {
    let suite = file_suite(
        "",
        &[
            ("a.fab", &hello_with_stdout("Salve, Munde!\n")),
            // No sections at all: only a clean exit is asked, whatever the program prints.
            ("nested/b.fab", HELLO),
            ("nested/c.fab", &format!("{HELLO}+++ text stderr\n\n")),
            ("dir/main.fab", HELLO),
            (
                "dir/case.toml",
                "version = 1\ninput = \"main.fab\"\n\n[expect]\ncheck_only = true\n\n[targets.interpreter]\n",
            ),
        ],
    );
    let output = run_corpus(suite.path(), "interpreter");
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = records(&output.stdout);
    let ids: Vec<&str> = rows
        .iter()
        .filter(|row| row["type"] == "case")
        .map(|row| row["case"].as_str().expect("case id"))
        .collect();
    assert_eq!(ids, ["a.fab", "dir", "nested/b.fab", "nested/c.fab"]);
    assert!(rows.iter().take(4).all(|row| row["status"] == "pass"));
    let summary = rows.last().expect("summary");
    assert_eq!(
        (summary["cases"].as_u64(), summary["passed"].as_u64()),
        (Some(4), Some(4))
    );
    // A single-file case runs in its own directory.
    let cwd = rows[2]["command"]["cwd"].as_str().expect("cwd");
    assert!(cwd.ends_with("cases/nested"), "{cwd}");

    // Its id selects it like any other.
    let selected = selected(suite.path(), &["--case", "nested/b.fab"]);
    assert_eq!(selected, (Some(0), strings(&["nested/b.fab"])));
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_single_file_case_fails_on_its_own_wrong_section() {
    let suite = file_suite(
        "",
        &[
            ("right.fab", &hello_with_stdout("Salve, Munde!\n")),
            ("wrong.fab", &hello_with_stdout("Vale, Munde!\n")),
        ],
    );
    let output = run_corpus(suite.path(), "interpreter");
    assert!(output.status.success());
    let rows = records(&output.stdout);
    assert_eq!(rows[0]["status"], "pass");
    assert_eq!(rows[1]["case"], "wrong.fab");
    assert_eq!(rows[1]["reason"], "stdout mismatch");
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_single_file_header_pins_a_rejection_and_a_default() {
    let source = format!("+++ toml\ndiagnostics = [\"E0528\"]\n+++ faber\n{REJECTED}");
    let suite = file_suite("", &[("rejected.fab", &source)]);
    for target in ["interpreter", "clif-jit"] {
        let output = run_corpus(suite.path(), target);
        assert_eq!(output.status.code(), Some(0));
        let rows = records(&output.stdout);
        assert_eq!(rows[0]["status"], "refused");
        assert_eq!(rows.last().expect("summary")["refused"], 1);
    }
    fs::write(
        suite.path().join("cases/rejected.fab"),
        format!("+++ toml\n[case.default]\noutcome = 'not-applicable'\n+++ faber\n{REJECTED}"),
    )
    .expect("obsolete default");
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(output.status.code(), Some(78));
    assert!(corpus_error_message(&output).contains("default"));
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_refuses_an_unknown_case_key_and_ignores_other_header_keys() {
    let typo = "+++ toml\n[case]\ncatagory = \"x\"\n+++ faber\nmain {\n}\n";
    let suite = file_suite("", &[("typo.fab", typo)]);
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(output.status.code(), Some(CONFIG));
    let message = corpus_error_message(&output);
    assert!(
        message.contains("catagory") && message.contains("typo.fab"),
        "{message}"
    );

    let corpus_keys = "+++ toml\ncategory = \"list\"\nkind = \"keyword\"\nexplains = [\"x\"]\nlocale = \"en\"\n+++ faber\nmain {\n}\n";
    let suite = file_suite("", &[("keys.fab", corpus_keys)]);
    let output = run_corpus(suite.path(), "interpreter");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_suite_refuses_a_stray_golden_beside_a_single_file_case() {
    let suite = file_suite("", &[("a.fab", HELLO), ("a.expected", "Salve, Munde!\n")]);
    let output = run_corpus(suite.path(), "interpreter");
    assert_eq!(output.status.code(), Some(CONFIG));
    assert!(corpus_error_message(&output).contains("a.expected"));
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_manifest_refuses_the_removed_file_path_keys_naming_them() {
    let shapes = [
        ("stdin = \"in.txt\"\n", "[targets.interpreter]\n", "stdin"),
        (
            "",
            "[expect]\nstdout = \"out.expected\"\n\n[targets.interpreter]\n",
            "stdout",
        ),
        (
            "",
            "[targets.interpreter]\n\n[targets.interpreter.expect]\nstderr = \"err.expected\"\n",
            "stderr",
        ),
    ];
    for (head, tail, key) in shapes {
        let suite = file_suite(
            "",
            &[
                ("c/main.fab", HELLO),
                (
                    "c/case.toml",
                    &format!("version = 1\ninput = \"main.fab\"\n{head}\n{tail}"),
                ),
            ],
        );
        let output = run_corpus(suite.path(), "interpreter");
        assert_eq!(output.status.code(), Some(CONFIG), "{key}");
        let message = corpus_error_message(&output);
        assert!(message.contains(&format!("`{key}`")), "{key}: {message}");
    }
}

/// A program with a public `twice` and a `main` printing `twice(4)`, its `+++ faber test`
/// section holding `tests`, and a stdout section holding `stdout`.
fn twice_with_tests(tests: &str, stdout: &str) -> String {
    format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn twice(int x) → int {{\n    return x * 2\n}}\n\nmain {{\n    print twice(4)\n}}\n\n+++ faber test\n{tests}\n+++ text stdout\n{stdout}"
    )
}

/// Run `faber corpus` on `source` written to `input` (extra arguments after the input).
fn corpus_on(input: &std::path::Path, source: &str, extra: &[&str]) -> std::process::Output {
    fs::write(input, source).expect("write input");
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .args(if extra.contains(&"--target") {
            &[][..]
        } else {
            &["--target", "interpreter"][..]
        })
        .arg(input)
        .args(extra)
        .output()
        .expect("run corpus file")
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_runs_a_test_section_on_the_runner_and_judges_it_beside_the_program() {
    let temp = tempfile::tempdir().expect("temporary input directory");
    let input = temp.path().join("input.fab");

    let pass = corpus_on(
        &input,
        &twice_with_tests("test \"doubles\" {\n    assert twice(2) ≡ 4\n}\n", "8\n"),
        &[],
    );
    assert!(
        pass.status.success(),
        "{}",
        String::from_utf8_lossy(&pass.stdout)
    );
    let row = &records(&pass.stdout)[0];
    assert_eq!(row["status"], "pass");
    assert_eq!(row["tests"]["passed"], 1);

    // A false assertion fails the case: before this step the corpus never ran test sections.
    let false_assert = corpus_on(
        &input,
        &twice_with_tests("test \"doubles\" {\n    assert twice(2) ≡ 5\n}\n", "8\n"),
        &[],
    );
    assert!(false_assert.status.success());
    let row = &records(&false_assert.stdout)[0];
    assert_eq!(row["status"], "fail");
    assert!(
        row["reason"].as_str().unwrap().contains("assertion failed"),
        "{row}"
    );

    // The program and its tests are separate oracles: a stdout mismatch still fails the case
    // when the tests pass, and the test counts are kept on the row.
    let wrong_stdout = corpus_on(
        &input,
        &twice_with_tests("test \"doubles\" {\n    assert twice(2) ≡ 4\n}\n", "9\n"),
        &[],
    );
    assert!(wrong_stdout.status.success());
    let row = &records(&wrong_stdout.stdout)[0];
    assert_eq!(row["reason"], "stdout mismatch");
    assert_eq!(row["tests"]["passed"], 1);

    // A skipped test is counted as skipped, never as a pass.
    let skipped = corpus_on(
        &input,
        &twice_with_tests(
            "test \"a\" {\n    assert twice(2) ≡ 4\n}\ntest \"b\" skip \"later\" {\n    assert twice(1) ≡ 9\n}\n",
            "8\n",
        ),
        &[],
    );
    assert!(
        skipped.status.success(),
        "{}",
        String::from_utf8_lossy(&skipped.stdout)
    );
    let row = &records(&skipped.stdout)[0];
    assert_eq!(row["tests"]["passed"], 1);
    assert_eq!(row["tests"]["skipped"], 1);

    // `only` fails the case instead of hiding the other tests, which still run.
    let only = corpus_on(
        &input,
        &twice_with_tests(
            "test \"a\" {\n    assert twice(2) ≡ 4\n}\ntest \"b\" only {\n    assert twice(1) ≡ 2\n}\n",
            "8\n",
        ),
        &[],
    );
    assert!(only.status.success());
    let row = &records(&only.stdout)[0];
    assert_eq!(row["status"], "fail");
    assert_eq!(row["tests"]["passed"], 1);
    assert!(
        row["reason"]
            .as_str()
            .unwrap()
            .contains("solum is forbidden"),
        "{row}"
    );

    // A test section that does not compile fails the case as tests that did not run.
    let broken = corpus_on(
        &input,
        &twice_with_tests("test \"x\" {\n    assert missing(1) ≡ 2\n}\n", "8\n"),
        &[],
    );
    assert!(broken.status.success());
    let row = &records(&broken.stdout)[0];
    assert!(
        row["reason"]
            .as_str()
            .unwrap()
            .starts_with("tests did not run"),
        "{row}"
    );
}

#[test]
fn corpus_judges_a_test_only_case_by_its_tests_on_the_runner_alone() {
    let temp = tempfile::tempdir().expect("temporary input directory");
    let input = temp.path().join("input.fab");

    let pass = corpus_on(
        &input,
        "+++ faber test\ntest \"arith\" {\n    assert 2 + 2 ≡ 4\n}\n",
        &[],
    );
    assert!(
        pass.status.success(),
        "{}",
        String::from_utf8_lossy(&pass.stdout)
    );
    assert_eq!(records(&pass.stdout)[0]["tests"]["passed"], 1);

    let fail = corpus_on(
        &input,
        "+++ faber test\ntest \"arith\" {\n    assert 2 + 2 ≡ 5\n}\n",
        &[],
    );
    assert!(fail.status.success());
    assert_eq!(records(&fail.stdout)[0]["status"], "fail");

    // The program commands still refuse a file that has no program
    // (PKG001:test_only_source, exit 65), rather than checking an empty one.
    let check = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("check")
        .arg(&input)
        .output()
        .expect("run check");
    assert_eq!(check.status.code(), Some(65));

    // The other lanes prove a program's output; a test-only case has none to prove.
    #[cfg(feature = "mir-clif")]
    {
        let clif = corpus_on(
            &input,
            "+++ faber test\ntest \"arith\" {\n    assert 2 + 2 ≡ 4\n}\n",
            &["--target", "clif-jit"],
        );
        let row = &records(&clif.stdout)[0];
        assert_eq!(row["status"], "pass", "{row}");
        assert_eq!(row["tests"]["passed"], 1, "{row}");
    }
}

#[test]
fn corpus_refuses_a_reject_case_that_carries_a_test_section() {
    let temp = tempfile::tempdir().expect("temporary input directory");
    let input = temp.path().join("input.fab");
    let refused = corpus_on(
        &input,
        "+++ toml\nlocale = \"en\"\ndiagnostics = [\"E0510\"]\n\n+++ faber\nmain {\n    print nope\n}\n\n+++ faber test\ntest \"x\" {\n    assert true\n}\n",
        &[],
    );
    assert!(!refused.status.success());
    let row = &records(&refused.stdout)[0];
    assert_eq!(row["type"], "error");
    assert!(
        row["message"]
            .as_str()
            .unwrap()
            .contains("cannot carry a +++ faber test section"),
        "{row}"
    );
}

#[cfg(feature = "hir-c")]
#[test]
fn corpus_c_runs_entryless_check_only_case_cleanly() {
    let runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/c")
        .canonicalize()
        .expect("C runtime directory");
    let suite = file_suite(
        &format!(
            "\n[targets.c]\nruntime = {:?}\nemit = \"c\"\nextension = \"c\"\nbuild = [\"cc\", \"-std=c11\", \"-I\", \"{{runtime}}\", \"-o\", \"{{artifact}}\", \"{{source}}\", \"-lm\"]\nrun = [\"{{artifact}}\"]\n",
            runtime
        ),
        &[(
            "library.fab",
            "+++ toml\nlocale = \"en\"\nno_expected = \"declaration-only\"\n\n[case.expect]\ncheck_only = true\n\n+++ faber\nfn answer() → int {\n    return 42\n}\n",
        )],
    );
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .arg(suite.path())
        .args(["--target", "c"])
        .output()
        .expect("run C corpus suite");
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[1]["cases"], 1, "{}", rows[1]);
    let row = &rows[0];
    assert_eq!(row["case"], "library.fab", "{row}");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["exit"], 0, "{row}");
}

/// The reference suite's own host-helper-effect case is declaration-only with
/// `check_only = true` and no entry, so the C lane must replace the emitter's no-entry trap
/// `main`, build the artifact through the harness default C recipe, and judge the case by its
/// lowering instead of the trap's exit 70.
#[cfg(feature = "hir-c")]
#[test]
fn corpus_c_runs_reference_host_helper_effect_case() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("corpus")
        .arg(root.join("corpus/reference"))
        .args(["--target", "c"])
        .args(["--case", "kernel/host-helper-effect.fab"])
        .output()
        .expect("run the reference suite on the C target");
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = records(&output.stdout);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[1]["cases"], 1, "{}", rows[1]);
    let row = &rows[0];
    assert_eq!(row["case"], "kernel/host-helper-effect.fab", "{row}");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["exit"], 0, "{row}");
}
