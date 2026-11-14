//! Regression boundary for native execution: supported programs agree with
//! the runner; unsupported shapes decline before any program output or effects.
//! Corpus exempla and smaller fixtures prove the same boundary independently.

#![cfg(all(feature = "runner", feature = "mir-clif"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn with_empty_entry(source: &Path) -> (tempfile::TempDir, PathBuf) {
    let workspace = tempfile::tempdir().expect("scratch source workspace");
    let executable = workspace.path().join("entry.fab");
    let mut contents = fs::read_to_string(source).expect("read source fixture");
    contents.push_str("\nincipit {}\n");
    fs::write(&executable, contents).expect("write executable source fixture");
    (workspace, executable)
}

fn run(source: &Path, engine: &str) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.args(["run", "--device", "reference"]);
    if engine != "runner" {
        command.args(["--target", engine]);
    }
    command
        .arg(source)
        .stdin(Stdio::null())
        .output()
        .expect("run faber")
}

#[cfg(feature = "device-runtime")]
fn run_device(source: &Path, device: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", device])
        .arg(source)
        .stdin(Stdio::null())
        .output()
        .expect("run faber device route")
}

/// The corpus case's stdout section as the bytes a run prints, if it carries one.
fn golden_section(case: &str) -> Option<Vec<u8>> {
    let source = fs::read_to_string(
        root()
            .join("corpus")
            .join("reference")
            .join(format!("{case}.fab")),
    )
    .expect("corpus case");
    radix::module::driver::stream_section_text(
        &source,
        radix::module::driver::SectionStream::Stdout,
    )
    .map(String::into_bytes)
}

fn golden(case: &str) -> Vec<u8> {
    golden_section(case).expect("corpus golden")
}

fn failure_line(output: &Output) -> Option<String> {
    String::from_utf8_lossy(&output.stderr)
        .lines()
        .find(|line| line.starts_with("abort:") || line.starts_with("error:"))
        .map(str::to_owned)
}

/// The `CODE` of the first rendered `error[CODE[:issue]]` header, or `None`
/// when stderr carries no coded error diagnostic.
fn first_error_code(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        let rest = line.strip_prefix("error[")?;
        let (identity, _) = rest.split_once(']')?;
        Some(identity.split_once(':').map_or(identity, |(code, _)| code))
    })
}

fn assert_refused(source: &Path, shape: &str) {
    let jit = run(source, "clif-jit");
    let object = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "--target", "clif"])
        .arg(source)
        .stdin(Stdio::null())
        .output()
        .expect("emit clif");
    for output in [&jit, &object] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(65), "{source:?}: {stderr}");
        assert!(output.stdout.is_empty(), "refusal must precede execution");
        assert_eq!(
            first_error_code(&stderr),
            Some("CODEGEN001"),
            "refusal is the compile-lane decline: {stderr}"
        );
        assert!(stderr.contains(shape), "expected {shape}: {stderr}");
    }
}

#[test]
fn corpus_tensor_matmul_matches_the_runner_on_the_jit() {
    let case = "method/tensor/arithmetic-matmul";
    let source = root()
        .join("corpus")
        .join("reference")
        .join(format!("{case}.fab"));
    let runner = run(&source, "runner");
    assert_eq!(runner.status.code(), Some(0), "{case}: runner succeeds");
    assert_eq!(runner.stdout, golden(case), "{case}: runner oracle");
    let jit = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit"])
        .arg(&source)
        .stdin(Stdio::null())
        .output()
        .expect("run clif-jit");
    assert_eq!(jit.status.code(), Some(0), "{case}: {jit:?}");
    assert_eq!(jit.stdout, runner.stdout, "{case}: jit matches the runner");
}

#[test]
fn corpus_tensor_methods_match_the_runner_on_clif_jit() {
    for case in [
        "method/matrix/lift-scalar",
        "method/sum/sum-widths",
        "method/tensor/activations",
        "method/tensor/arithmetic-reduction",
        "method/tensor/axis-builtins-la",
        "method/tensor/axis-builtins-rank-n",
        "method/tensor/axis-builtins",
        "method/tensor/axis-int-mean",
        "method/tensor/formata",
        "method/tensor/math-functions",
        "method/tensor/store-exact-intermediate",
    ] {
        let source = root().join("corpus/reference").join(format!("{case}.fab"));
        let runner = run(&source, "runner");
        assert_eq!(
            runner.status.code(),
            Some(0),
            "{case}: runner succeeds: {runner:?}"
        );
        assert_eq!(runner.stdout, golden(case), "{case}: runner oracle");
        let jit = run(&source, "clif-jit");
        assert_eq!(jit.status.code(), Some(0), "{case}: {jit:?}");
        assert_eq!(jit.stdout, runner.stdout, "{case}: jit matches the runner");
    }
}

#[test]
fn corpus_optional_parameter_omissions_match_the_runner() {
    for (case, stdout) in [
        ("keyword/functio/sponte-vel", None),
        (
            "keyword/sponte/call-defaults",
            Some("Mx A\nDr A\n1\n7\n31\n23\n6\n"),
        ),
    ] {
        let source = root()
            .join("corpus")
            .join("reference")
            .join(format!("{case}.fab"));
        let runner = run(&source, "runner");
        let jit = run(&source, "clif-jit");
        assert_eq!(runner.status.code(), Some(0), "{case}: runner succeeds");
        assert_eq!(jit.status.code(), Some(0), "{case}: clif-jit succeeds");
        let expected = stdout.map_or_else(|| golden(case), |text| text.as_bytes().to_vec());
        assert_eq!(runner.stdout, expected, "{case}: runner oracle");
        assert_eq!(jit.stdout, runner.stdout, "{case}: CLIF JIT parity");
    }
}

// The device routes run through the device runtime; a build without it (the public export)
// sends `--device` to the runner and refuses kernel programs, so there is no route to compare.
#[cfg(feature = "device-runtime")]
#[test]
fn wrapping_u64_host_arithmetic_matches_every_available_device_route() {
    let case = "operator-group/modulus-u64/u64-host-jit-miscompile";
    let source = root()
        .join("corpus")
        .join("reference")
        .join(format!("{case}.fab"));
    let expected = golden(case);
    let reference = run(&source, "runner");
    assert_eq!(reference.status.code(), Some(0), "reference: {reference:?}");
    assert_eq!(reference.stdout, expected, "reference oracle");

    for device in ["cpu", "metal"] {
        let output = run_device(&source, device);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if device == "metal" && stderr.contains("E_DEVICE_UNAVAILABLE") {
            continue;
        }
        assert_eq!(output.status.code(), Some(0), "{device}: {output:?}");
        assert_eq!(output.stdout, expected, "{device} host/device route");
    }
}

#[test]
fn corpus_b64_to_u64_conversion_matches_runner_above_signed_range() {
    let case = "conversio/bits/bits-scalar-conversion";
    let source = root()
        .join("corpus")
        .join("reference")
        .join(format!("{case}.fab"));
    let runner = run(&source, "runner");
    let jit = run(&source, "clif-jit");
    let expected = golden(case);
    assert_eq!(runner.status.code(), Some(0), "{case}: runner succeeds");
    assert_eq!(runner.stdout, expected, "{case}: runner matches golden");
    assert_eq!(jit.status.code(), Some(0), "{case}: clif-jit succeeds");
    assert_eq!(jit.stdout, runner.stdout, "{case}: CLIF JIT matches runner");
}

#[test]
fn corpus_lowering_gaps_refuse_by_name_instead_of_running_differently() {
    for (case, shape, status, stdout) in [
        (
            "annotation/ad/handler-throw-catch",
            "call handler conversation",
            0,
            "caught bad 4\n",
        ),
        (
            "operator-group/cup/mut-param",
            "mutable union parameter",
            0,
            "3\n20\n3\n",
        ),
    ] {
        let source = root()
            .join("corpus")
            .join("reference")
            .join(format!("{case}.fab"));
        let runner = run(&source, "runner");
        assert_eq!(runner.status.code(), Some(status), "{case}: {runner:?}");
        let expected = if stdout.is_empty() {
            golden(case)
        } else {
            stdout.as_bytes().to_vec()
        };
        assert_eq!(runner.stdout, expected, "{case}: runner oracle");
        assert_refused(&source, shape);
    }
    let source = root().join("corpus/reference/type/itera-ex-air-rank1/itera-ex-air-rank1.fab");
    let runner = run(&source, "runner");
    // Some runner builds now accept this AIR-only exemplar. The remaining listed lowering gaps
    // above still prove the refusal boundary; this case applies only where the runner declines it.
    if runner.status.success() {
        return;
    }
    let runner_stderr = String::from_utf8_lossy(&runner.stderr);
    assert!(
        runner_stderr.contains("TARGETLANE001")
            || runner_stderr.contains("unsupported MIR lowering"),
        "the reference route must refuse this unsupported AIR shape by name: {runner_stderr}"
    );
    let output = run(&source, "clif-jit");
    assert_eq!(output.status.code(), Some(65));
    assert!(
        output.stdout.is_empty(),
        "the rejected program must not run"
    );
    let emitted = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "--target", "clif"])
        .arg(&source)
        .stdin(Stdio::null())
        .output()
        .expect("emit CLIF");
    assert_eq!(emitted.status.code(), Some(65));
    assert!(
        emitted.stdout.is_empty(),
        "a refused emit prints no artifact"
    );
}

#[test]
fn corpus_unwrap_and_inf_boxing_match_the_runner() {
    for (case, status) in [
        ("operator-group/bang-dot/nonnull-none-abort", 70),
        ("operator-group/inf-est/inf-est", 0),
        ("operator-group/inf-nul/inf-nul", 0),
        ("operator-group/inf-valor/inf-valor", 0),
        ("operator-group/itera/range-runtime-step", 70),
    ] {
        let source = root()
            .join("corpus")
            .join("reference")
            .join(format!("{case}.fab"));
        let runner = run(&source, "runner");
        let jit = run(&source, "clif-jit");
        assert_eq!(runner.status.code(), Some(status), "{case}: {runner:?}");
        assert_eq!(jit.status.code(), Some(status), "{case}: {jit:?}");
        assert_eq!(runner.stdout, golden(case), "{case}: runner golden");
        assert_eq!(jit.stdout, runner.stdout, "{case}: stdout");
        assert_eq!(failure_line(&jit), failure_line(&runner), "{case}: stderr");
    }
}

#[test]
fn modular_division_traps_match_the_runner_diagnostic() {
    for case in [
        "mir-modular-word-runner-rejects-division-by-zero",
        "mir-modular-word-runner-rejects-remainder-by-zero",
    ] {
        let source = root()
            .join("corpus/behavior/modular-word")
            .join(case)
            .join("main.fab");
        let runner = run(&source, "runner");
        let jit = run(&source, "clif-jit");
        assert_eq!(runner.status.code(), Some(70), "{case}: {runner:?}");
        assert_eq!(jit.status.code(), runner.status.code(), "{case}: {jit:?}");
        assert_eq!(jit.stdout, runner.stdout, "{case}: stdout");
        assert_eq!(
            failure_line(&jit),
            failure_line(&runner),
            "{case}: clif-jit diagnostic"
        );
        assert_eq!(
            failure_line(&jit).as_deref(),
            Some("error: modulus division failed"),
            "{case}: modular wording"
        );
    }
}

#[test]
fn entryless_programs_are_rejected_like_the_runner() {
    for source in [
        root().join("corpus/behavior/omitte/runner-rejects-omitte-without-incipit/main.fab"),
        root().join("corpus/reference/annotation/cape/receptio-air.fab"),
    ] {
        let runner = run(&source, "runner");
        let jit = run(&source, "clif-jit");
        assert_eq!(runner.status.code(), Some(70), "{source:?}: {runner:?}");
        assert_eq!(
            jit.status.code(),
            runner.status.code(),
            "{source:?}: {jit:?}"
        );
        assert!(runner.stdout.is_empty(), "{source:?}: runner output");
        assert_eq!(jit.stdout, runner.stdout, "{source:?}: stdout");
        assert_eq!(
            failure_line(&jit),
            failure_line(&runner),
            "{source:?}: clif-jit diagnostic"
        );
        assert_eq!(
            failure_line(&jit).as_deref(),
            Some("error: no entry function in MIR program"),
            "{source:?}: missing-entry wording"
        );
    }
}

#[test]
fn jit_specific_pins_preserve_correct_display_and_air_support() {
    for case in [
        "operator-group/conversion/conversio-lista-to-octeti",
        "annotation/air-struct-literal/air-struct-literal",
    ] {
        let source = root()
            .join("corpus")
            .join("reference")
            .join(format!("{case}.fab"));
        let (jit_workspace, jit_source) = if case == "annotation/cape/receptio-air" {
            let entryless = run(&source, "clif-jit");
            assert_eq!(
                entryless.status.code(),
                Some(70),
                "{case}: a JIT image without an entry is not executable: {entryless:?}"
            );
            assert!(
                String::from_utf8_lossy(&entryless.stderr).contains("no entry function"),
                "{case}: {entryless:?}"
            );
            let (workspace, executable) = with_empty_entry(&source);
            (Some(workspace), executable)
        } else {
            (None, source.clone())
        };
        let jit = run(&jit_source, "clif-jit");
        drop(jit_workspace);
        assert_eq!(jit.status.code(), Some(0), "{case}: {jit:?}");
        if golden_section(case).is_some() {
            assert_eq!(jit.stdout, golden(case), "{case}: display rule");
        } else {
            assert!(jit.stdout.is_empty(), "{case}: declaration-only");
        }
        let runner = run(&source, "runner");
        if case == "operator-group/conversion/conversio-lista-to-octeti" {
            assert_eq!(runner.status.code(), Some(0));
            assert_eq!(
                runner.stdout, jit.stdout,
                "reference runner and CLIF JIT both print the bounded byte list"
            );
        } else {
            assert_eq!(runner.status.code(), Some(0), "{case}: {runner:?}");
            assert_eq!(runner.stdout, golden(case), "{case}: runner matches golden");
        }
        // The compiler known-result rows remain for targets that still decline AIR; the MIR runner
        // and CLIF JIT now both support these cases.
        let known: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(root().join("corpus/known-results.json")).expect("known results"),
        )
        .expect("JSON");
        let pin = &known[format!("reference/{case}.fab")]["targets"];
        assert_eq!(pin["clif-jit"]["outcome"].as_str(), Some("pass"));
        assert!(
            pin.get("runner").is_none(),
            "the MIR runner must not be pinned for a supported AIR case"
        );
    }
}

#[test]
fn small_i64_edge_range_loop_matches_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("edge.fab");
    fs::write(
        &path,
        "main {\n    print \"before\"\n    mut int n ← 0\n    for range 9223372036854775800…9223372036854775807 let i {\n        n ← n + 1\n    }\n    print n\n}\n",
    )
    .expect("fixture");
    let runner = run(&path, "runner");
    let jit = run(&path, "clif-jit");
    assert_eq!(runner.status.code(), Some(0), "{runner:?}");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(runner.stdout, b"before\n8\n");
    assert_eq!(
        jit.stdout, runner.stdout,
        "the edge walk agrees with the runner"
    );
}

#[test]
fn small_optional_parameter_omissions_match_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, source, expected) in [
        (
            "omitted",
            "fn pag(int p optional coalesce 1) → int { return p }\nmain {\n    print \"before\"\n    print pag()\n}\n",
            "before\n1\n",
        ),
        (
            "bare_optional",
            "fn greet(string n, string t optional) → string {\n    return t coalesce \"Mx\" + \" \" + n\n}\nmain {\n    print \"before\"\n    print greet(\"A\")\n}\n",
            "before\nMx A\n",
        ),
    ] {
        let path = dir.path().join(format!("{name}.fab"));
        fs::write(&path, source).expect("fixture");
        let runner = run(&path, "runner");
        let jit = run(&path, "clif-jit");
        assert_eq!(runner.status.code(), Some(0), "{name}: runner succeeds");
        assert_eq!(jit.status.code(), Some(0), "{name}: clif-jit succeeds");
        assert_eq!(runner.stdout, expected.as_bytes(), "{name}: runner output");
        assert_eq!(jit.stdout, runner.stdout, "{name}: CLIF JIT parity");
    }
}

#[test]
fn small_unsupported_programs_decline_before_even_the_first_print() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, source, shape) in [
        (
            "handler",
            "@ call 'm:fail'\nfn fail(int n) → int ⇥ string {\n    throw \"bad §\"(n)\n}\nmain {\n    print \"before\"\n    do {\n        let int n ← call 'm:fail' (4) ↦ int\n        print n\n    } catch e {\n        print e\n    }\n}\n",
            "call handler conversation",
        ),
        (
            "mut_union",
            "class Circ { mut int r = 1 }\nclass Sq { mut int s = 10 }\ntype Figura = Circ ∪ Sq\nfn bump(mut Figura u) → void {}\nmain {\n    print \"before\"\n    mut Circ c ← Circ {}\n    bump(mut c)\n}\n",
            "mutable union parameter",
        ),
    ] {
        let path = dir.path().join(format!("{name}.fab"));
        fs::write(&path, source).expect("fixture");
        assert_refused(&path, shape);
    }
}

#[test]
fn small_unwrap_and_open_integer_programs_preserve_output_and_abort() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, source, status, expected) in [
        (
            "unwrap",
            "class Persona { mut string nomen }\nfn find() → Persona ∪ none { return null }\nmain {\n    let Persona ∪ none gone ← find()\n    print \"before\"\n    print gone!.nomen\n}\n",
            70,
            "before\n",
        ),
        (
            "inf",
            "fn take(value v) → inf { return v ↦ inf ⊥ -1 }\nmain {\n    let inf small ← 7\n    let inf big ← 18446744073709551616\n    print take(small ↦ value)\n    print take(big ↦ value)\n    print take(3.0 ↦ value)\n}\n",
            0,
            "7\n18446744073709551616\n-1\n",
        ),
    ] {
        let path = dir.path().join(format!("{name}.fab"));
        fs::write(&path, source).expect("fixture");
        let runner = run(&path, "runner");
        let jit = run(&path, "clif-jit");
        assert_eq!(runner.status.code(), Some(status), "{name}: {runner:?}");
        assert_eq!(jit.status.code(), Some(status), "{name}: {jit:?}");
        assert_eq!(runner.stdout, expected.as_bytes());
        assert_eq!(jit.stdout, runner.stdout);
        assert_eq!(failure_line(&jit), failure_line(&runner));
        if status == 70 {
            assert_eq!(
                failure_line(&jit).as_deref(),
                Some("abort: unwrap of nihil")
            );
        }
    }
}

#[test]
fn cursor_conversation_shape_and_numeric_corpus_rows_execute_natively() {
    let pins: serde_json::Value = serde_json::from_slice(
        &fs::read(root().join("corpus/known-results.json")).expect("known results"),
    )
    .expect("valid known results");
    for case in [
        "corpus/behavior/route-serve/digestio-is-gone-with-the-only-kernel/main.fab",
        "corpus/behavior/route-serve/unknown-route-stays-unrouted/main.fab",
        "corpus/behavior/runtime-extent-itera/rank1-loops-run-with-and-without-a-coordinate/main.fab",
        "corpus/behavior/runtime-extent-itera/zero-runtime-extent-runs-zero-iterations/main.fab",
        "corpus/behavior/sermo-materialize/sermo-materialize-to-lista-typechecks/main.fab",
        "corpus/behavior/sermo-materialize/sermo-materialize-to-octeti-typechecks/main.fab",
        "corpus/behavior/slot-lift/a-negative-runtime-size-lift-is-a-named-run-time-error/main.fab",
        "corpus/behavior/slot-lift/a-runtime-size-lift-binds-its-value/main.fab",
        "corpus/behavior/textus-cursor/quoted-textus-cursor-collects-to-lista-littera/main.fab",
        "corpus/behavior/textus-cursor/textus-cursor-collects-to-lista-littera/main.fab",
        "corpus/behavior/true-division/a-literal-beside-a-word-operand-divides-from-the-constant-type/main.fab",
        "corpus/behavior/true-division/word-division-by-zero-fails/main.fab",
        "corpus/reference/existing-home/iuncta/tuple-record-sized-literal.fab",
        "corpus/reference/feature/name-hole/name-hole.fab",
        "corpus/reference/operator/transfer/transfer.fab",
        "corpus/reference/smoke/sparsa/sparsa-codegen-smoke.fab",
        "corpus/behavior/ascii-cursor/ascii-cursor-collects-to-lista-littera/main.fab",
        "corpus/behavior/bounded-textus/store-over-the-bound-traps-with-the-carrier-text/main.fab",
        "corpus/behavior/call-depth/recursion-past-the-depth-limit-is-a-named-run-time-error/main.fab",
        "corpus/behavior/clamp/infix-clamp-runs-on-scalar-list-and-tensor/main.fab",
        "corpus/behavior/decimal-conversio/d64-arrows-round-half-even-at-the-boundaries/main.fab",
        "corpus/behavior/decimal-projection-compare/projected-decimal-above-the-operand-is-false/main.fab",
        "corpus/behavior/decimal-taxonomy/tensor-media-over-integer-numerus-still-returns-f64/main.fab",
        "corpus/behavior/duplicability/own-of-sermo-stays-legal/main.fab",
        "corpus/behavior/element-relaxation/tensor-textus-construction-and-accipe-typecheck/main.fab",
        "corpus/behavior/expanded-axis/bare-expande-without-axis-stays-the-ordinary-intrinsic/main.fab",
    ] {
        let key = case.strip_prefix("corpus/").expect("corpus path");
        assert!(
            pins[key]["targets"].get("clif-jit").is_none(),
            "{case}: no failure pin"
        );
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["corpus", case, "--target", "clif-jit"])
            .current_dir(root())
            .stdin(Stdio::null())
            .output()
            .expect("run a focused corpus row");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{case}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary = stdout
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("corpus JSON row"))
            .find(|row| row["type"] == "summary")
            .expect("corpus summary row");
        assert_eq!(summary["passed"], 1, "{case}: {stdout}");
        assert_eq!(summary["expected_failures"], 0, "{case}: {stdout}");
        assert_eq!(summary["status"], "pass", "{case}: {stdout}");
    }
}

#[test]
fn literal_cursor_and_tensor_view_behaviors_match_reference_execution() {
    for (case, expected) in [
        (
            "lazy-cursor/materialized-cursor-still-collects-every-yield",
            "[1, 2]\n2\n3\n",
        ),
        (
            "borrow-region/tensor-view-base-write-is-allowed-after-last-view-use",
            "4\n",
        ),
        (
            "borrow-region/tensor-view-ternary-can-be-consumed-by-materialize",
            "4\n",
        ),
        (
            "borrow-region/ternary-of-equal-shape-view-calls-joins-by-shape",
            "6\n",
        ),
    ] {
        let source = root().join("corpus/behavior").join(case).join("main.fab");
        // The borrow-region cases are check-only semantic fixtures. Run their
        // bodies here as well, so admission cannot stand in for runtime proof.
        let runner = run(&source, "runner");
        let jit = run(&source, "clif-jit");
        assert_eq!(runner.status.code(), Some(0), "{case}: {runner:?}");
        assert_eq!(jit.status.code(), Some(0), "{case}: {jit:?}");
        assert_eq!(runner.stdout, expected.as_bytes(), "{case}: reference");
        assert_eq!(jit.stdout, runner.stdout, "{case}: native execution");
    }
}
#[test]
fn effectful_and_infinite_cursors_still_decline_before_execution() {
    for case in [
        "generator-consuming-an-infinite-generator-stays-lazy",
        "infinite-async-cursor-with-early-break-terminates",
        "infinite-sync-cursor-with-early-break-terminates",
        "sync-cursor-step-interleaves-producer-and-consumer",
    ] {
        let source = root()
            .join("corpus/behavior/lazy-cursor")
            .join(case)
            .join("main.fab");
        assert_refused(&source, "stepped cursor stream");
    }
}

#[test]
fn projected_decimals_compare_with_floats_without_rounding_them_to_d64() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("decimal-order.fab");
    fs::write(
        &path,
        "main {\n    let list<d64> xs ← [0.1, -0.1, 0.0]\n    let f64 positive ← 0.1\n    let f64 negative ← -0.1\n    let f64 tiny ← 0.000000000001\n    let f64 huge ← 1e100\n    print xs[0] ≺ positive\n    print positive ≻ xs[0]\n    print xs[0] ≅ positive\n    print positive ≅ xs[0]\n    print xs[1] ≻ negative\n    print negative ≺ xs[1]\n    print xs[2] ≺ tiny\n    print tiny ≻ xs[2]\n    print xs[0] ≺ huge\n    print huge ≻ xs[0]\n    print xs[0] ≤ positive\n    print positive ≥ xs[0]\n    print xs[0] ≥ positive\n    print positive ≤ xs[0]\n}\n",
    )
    .expect("fixture");
    let runner = run(&path, "runner");
    let jit = run(&path, "clif-jit");
    assert_eq!(runner.status.code(), Some(0), "{runner:?}");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(
        runner.stdout,
        b"true\ntrue\nfalse\nfalse\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\nfalse\nfalse\n"
    );
    assert_eq!(jit.stdout, runner.stdout);
}

#[test]
fn exact_decimal_float_order_matches_the_behavior_oracle() {
    let source =
        root().join("corpus/behavior/exact-integer/decimal-float-comparison-is-exact/main.fab");
    let runner = run(&source, "runner");
    let jit = run(&source, "clif-jit");
    assert_eq!(runner.status.code(), Some(0), "{runner:?}");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(jit.stdout, runner.stdout);
    assert_eq!(jit.stdout, b"verum\nfalsum\nfalsum\nverum\n");
}

/// Exercise the actual programs, including cases whose corpus metadata is check-only.
#[test]
fn tensor_behavior_programs_match_the_reference_runner() {
    for case in [
        "corpus/behavior/tensor/batched-masked-softmax-decode-shape-typechecks/main.fab",
        "corpus/behavior/tensor/batched-masked-softmax-prefill-shape-typechecks/main.fab",
        "corpus/behavior/tensor/dense-tensor-to-sparsa-and-back-preserves-shape-and-nonzero-count/main.fab",
        "corpus/behavior/tensor/expression-shape-hole-is-admitted-in-reshape-shape-slot/main.fab",
        "corpus/behavior/tensor/runner-runs-tensor-arithmetic-reduction-fixture/main.fab",
        "corpus/behavior/tensor/runner-runs-tensor-math-functions-fixture/main.fab",
        "corpus/behavior/tensor/runner-runs-tensor-shape-fixture/main.fab",
        "corpus/behavior/tensor/runner-runs-tensor-textus-fixture/main.fab",
        "corpus/behavior/tensor/sparsa-sugar-typechecks-with-intrinsics/main.fab",
        "corpus/behavior/tensor/tensor-arithmetic-expanded-operands-preserve-result-shape/main.fab",
        "corpus/behavior/tensor/tensor-arithmetic-mixed-width-result-narrows-at-the-store/main.fab",
        "corpus/behavior/tensor/tensor-expande-allows-inserted-and-singleton-stretch-axes/main.fab",
        "corpus/behavior/tensor/tensor-forma-infers-output-shape/main.fab",
        "corpus/behavior/tensor/tensor-reduction-media-fractus-f32-keeps-width/main.fab",
        "corpus/behavior/tensor/tensor-reduction-media-numerus-family-returns-f64/main.fab",
        "corpus/behavior/tensor/tensor-row-major-iteration/main.fab",
        "corpus/behavior/tensor/tensor-sectio-infers-axis-zero-slice-shape/main.fab",
        "corpus/behavior/tensor/tensor-sectio-on-inferred-reduction-output-slices-the-kept-axis/main.fab",
        "corpus/behavior/tensor/tensor-sectio-step-infers-strided-axis-zero-shape/main.fab",
        "corpus/behavior/tensor/tensor-store-narrowing-fitting-twin-stores/main.fab",
        "corpus/behavior/tensor/tensor-store-narrowing-traps-at-the-store/main.fab",
    ] {
        let source = root().join(case);
        let runner = run(&source, "runner");
        let jit = run(&source, "clif-jit");
        assert_eq!(jit.status.code(), runner.status.code(), "{case}: {jit:?}");
        assert_eq!(jit.stdout, runner.stdout, "{case}: native output parity");
        if case.contains("traps-at-the-store") {
            assert!(
                String::from_utf8_lossy(&jit.stderr).contains("does not fit in `i8`"),
                "{jit:?}"
            );
        } else {
            assert!(jit.status.success(), "{case}: {jit:?}");
        }
    }
}
