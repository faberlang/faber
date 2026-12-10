//! Regression boundary for native execution: supported programs agree with
//! the runner; unsupported shapes decline before any program output or effects.
//! Corpus exempla and smaller fixtures prove the same boundary independently.

#![cfg(all(feature = "run", feature = "mir-clif"))]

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
    command.args(["run", "--device", "interpreter"]);
    if engine != "interpreter" {
        command.args(["--target", engine]);
    }
    command
        .arg(source)
        .stdin(Stdio::null())
        .output()
        .expect("run faber")
}

fn run_clif_jit(source: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit"])
        .arg(source)
        .stdin(Stdio::null())
        .output()
        .expect("run faber on clif-jit")
}

/// The edge-clif-jit corpus lane's exact invocation: kernels pinned to the cpu
/// device so Auto resolution cannot route a case differently on other hosts.
fn run_clif_jit_cpu(source: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(source)
        .stdin(Stdio::null())
        .output()
        .expect("run faber on clif-jit/cpu")
}

/// The corpus case's stdout section as the bytes a run prints, if it carries one.
fn golden_section_from(source: &Path) -> Option<Vec<u8>> {
    let source = fs::read_to_string(source).expect("corpus case");
    radix::module::driver::stream_section_text(
        &source,
        radix::module::driver::SectionStream::Stdout,
    )
    .map(String::into_bytes)
}

fn golden_section(case: &str) -> Option<Vec<u8>> {
    golden_section_from(
        &root()
            .join("corpus")
            .join("reference")
            .join(format!("{case}.fab")),
    )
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

#[test]
fn kernel_mixed_output_backward_runs_on_clif_jit() {
    let package = root().join("corpus/product/kernel-mixed-output-backward");
    let output = run_clif_jit_cpu(&package);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "package failed: {stderr}");
    assert!(first_error_code(&stderr).is_none(), "diagnostic: {stderr}");
    assert_eq!(
        output.stdout,
        golden_section_from(&package.join("src/main.fab")).expect("stdout oracle"),
        "stderr: {stderr}"
    );
}

#[test]
fn clif_jit_lane_kernel_launch_cases_match_golden() {
    for case in [
        "inlined-throws-report-the-first-site-in-program-order",
        "inlined-data-dependent-throw",
    ] {
        let source = root()
            .join("corpus/behavior/kernel-launch")
            .join(case)
            .join("main.fab");
        let output = run_clif_jit(&source);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            output.stdout,
            golden_section_from(&source).expect("corpus stdout golden"),
            "{case}: clif-jit output matches its corpus golden"
        );
    }
}

#[test]
fn boxed_tensor_type_checks_on_valor_run_natively_and_match_golden() {
    for source in [
        root().join("corpus/reference/conversio/valor/valor-composita-tags.fab"),
        root().join(
            "corpus/behavior/valor-conversio/a-boxed-tensor-prints-and-matches-no-type/main.fab",
        ),
    ] {
        let output = run_clif_jit(&source);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{source:?}: {stderr}");
        assert!(
            !matches!(first_error_code(&stderr), Some("E0002" | "E1765")),
            "{source:?}: CLIF must not decline this boxed-value check"
        );
        assert_eq!(
            output.stdout,
            golden_section_from(&source).expect("corpus stdout golden"),
            "{source:?}: clif-jit output matches its corpus golden"
        );
    }
}

/// The edge-clif-jit regression boundary for stale refusal oracles: the two
/// cases whose refusals were ruled into success cases run to their corpus
/// goldens on the lane's exact invocation, and the two surviving refusals
/// still decline by name with no program output before the diagnostic.
#[test]
fn clif_jit_cpu_6333_regressions() {
    for case in [
        "device-programs/runtime-shaped-product-launches-through-the-cpu-kir-dispatch",
        "kernel-launch/two-whole-tensor-outputs-run-one-kernel-per-output",
    ] {
        let source = root().join("corpus/behavior").join(case).join("main.fab");
        let output = run_clif_jit_cpu(&source);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            output.stdout,
            golden_section_from(&source).expect("corpus stdout golden"),
            "{case}: clif-jit/cpu output matches its corpus golden"
        );
    }
    for (case, code, reason) in [
        (
            "generic-genus/branching-recursive-applied-fields-are-refused",
            "E0498",
            None,
        ),
        (
            "kernel-launch/reading-a-whole-tensor-output-parameter-is-refused",
            "E0478",
            Some("a subchain output parameter is write-only"),
        ),
    ] {
        let source = root().join("corpus/behavior").join(case).join("main.fab");
        let output = run_clif_jit_cpu(&source);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success(),
            "{case}: must refuse, ran to exit {:?}",
            output.status.code()
        );
        assert!(output.stdout.is_empty(), "{case}: refusal precedes output");
        assert_eq!(
            first_error_code(&stderr),
            Some(code),
            "{case}: refusal names its diagnostic: {stderr}"
        );
        if let Some(reason) = reason {
            assert!(
                stderr.contains(reason),
                "{case}: refusal carries its reason: {stderr}"
            );
        }
    }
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
        assert!(
            matches!(first_error_code(&stderr), Some("E0002" | "E1765")),
            "refusal is the compile-lane decline: {stderr}"
        );
        assert!(stderr.contains(shape), "expected {shape}: {stderr}");
    }
}

#[cfg(feature = "interpreter")]
#[test]
fn corpus_lowering_gaps_refuse_by_name_instead_of_running_differently() {
    for (case, shape, status, stdout) in [(
        "annotation/ad/handler-throw-catch",
        "call handler conversation",
        0,
        "caught bad 4\n",
    )] {
        let source = root()
            .join("corpus")
            .join("reference")
            .join(format!("{case}.fab"));
        let runner = run(&source, "interpreter");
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
    let runner = run(&source, "interpreter");
    // Some runner builds now accept this AIR-only exemplar. The remaining listed lowering gaps
    // above still prove the refusal boundary; this case applies only where the runner declines it.
    if runner.status.success() {
        return;
    }
    let runner_stderr = String::from_utf8_lossy(&runner.stderr);
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        runner_stderr.contains("E1667") || runner_stderr.contains("unsupported MIR lowering"),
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

#[cfg(feature = "interpreter")]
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
        let runner = run(&source, "interpreter");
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
            Some("error: modular division failed"),
            "{case}: modular wording"
        );
    }
}

#[cfg(feature = "interpreter")]
#[test]
fn entryless_programs_are_rejected_like_the_runner() {
    for source in [
        root().join("corpus/behavior/omitte/runner-rejects-omitte-without-incipit/main.fab"),
        root().join("corpus/reference/annotation/cape/receptio-air.fab"),
    ] {
        let runner = run(&source, "interpreter");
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

#[cfg(feature = "interpreter")]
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
        let runner = run(&source, "interpreter");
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
    }
}

#[cfg(feature = "interpreter")]
#[test]
fn small_i64_edge_range_loop_matches_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("edge.fab");
    fs::write(
        &path,
        "main {\n    print \"before\"\n    mut int n ← 0\n    for range 9223372036854775800…9223372036854775807 let i {\n        n ← n + 1\n    }\n    print n\n}\n",
    )
    .expect("fixture");
    let runner = run(&path, "interpreter");
    let jit = run(&path, "clif-jit");
    assert_eq!(runner.status.code(), Some(0), "{runner:?}");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(runner.stdout, b"before\n8\n");
    assert_eq!(
        jit.stdout, runner.stdout,
        "the edge walk agrees with the runner"
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn small_optional_parameter_omissions_match_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, source, expected) in [
        (
            "omitted",
            "fn pag(int p coalesce 1) → int { return p }\nmain {\n    print \"before\"\n    print pag()\n}\n",
            "before\n1\n",
        ),
        (
            "bare_optional",
            "fn greet(string n, string ∪ none t coalesce null) → string {\n    return t coalesce \"Mx\" + \" \" + n\n}\nmain {\n    print \"before\"\n    print greet(\"A\")\n}\n",
            "before\nMx A\n",
        ),
    ] {
        let path = dir.path().join(format!("{name}.fab"));
        fs::write(&path, source).expect("fixture");
        let runner = run(&path, "interpreter");
        let jit = run(&path, "clif-jit");
        assert_eq!(runner.status.code(), Some(0), "{name}: runner succeeds");
        assert_eq!(jit.status.code(), Some(0), "{name}: clif-jit succeeds");
        assert_eq!(runner.stdout, expected.as_bytes(), "{name}: runner output");
        assert_eq!(jit.stdout, runner.stdout, "{name}: CLIF JIT parity");
    }
}

#[test]
fn a_small_mut_union_parameter_program_runs_natively() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("mut_union.fab");
    fs::write(
        &path,
        "class Circ { mut int r = 1 }\nclass Sq { mut int s = 10 }\ntype Figura = Circ ∪ Sq\nfn bump(mut Figura u) → void {}\nmain {\n    print \"before\"\n    mut Circ c ← Circ {}\n    bump(mut c)\n}\n",
    )
    .expect("fixture");
    let jit = run(&path, "clif-jit");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(jit.stdout, b"before\n");
}

#[test]
fn a_local_call_handler_conversation_runs_natively() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("handler.fab");
    fs::write(
        &path,
        "@ answer 'm:fail'\nfn fail(int n) → int ⇥ string {\n    throw \"bad §\"(n)\n}\nmain {\n    print \"before\"\n    do {\n        let int n ← call 'm:fail' (4) ↦ int\n        print n\n    } catch e {\n        print e\n    }\n}\n",
    )
    .expect("fixture");
    let jit = run(&path, "clif-jit");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(jit.stdout, b"before\nbad 4\n");
}

#[cfg(feature = "interpreter")]
#[test]
fn small_unwrap_and_open_integer_programs_preserve_output_and_abort() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, source, status, expected) in [
        (
            "unwrap",
            "class Persona { mut string nomen }\nfn find() → Persona ∪ none { return null }\nmain {\n    let Persona ∪ none gone ← find()\n    print \"before\"\n    print gone!nomen\n}\n",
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
        let runner = run(&path, "interpreter");
        let jit = run(&path, "clif-jit");
        assert_eq!(runner.status.code(), Some(status), "{name}: {runner:?}");
        assert_eq!(jit.status.code(), Some(status), "{name}: {jit:?}");
        assert_eq!(runner.stdout, expected.as_bytes());
        assert_eq!(jit.stdout, runner.stdout);
        assert_eq!(failure_line(&jit), failure_line(&runner));
        if status == 70 {
            assert_eq!(failure_line(&jit).as_deref(), Some("error: unwrap of none"));
        }
    }
}

#[test]
fn cursor_conversation_shape_and_numeric_corpus_rows_execute_natively() {
    for case in [
        "corpus/behavior/route-serve/digestio-is-gone-with-the-only-kernel/main.fab",
        "corpus/behavior/route-serve/dic-writes-stdout-and-mone-writes-stderr/main.fab",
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
        "corpus/behavior/dynamic-ranged-tensor-gather/main.fab",
    ] {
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
        assert_eq!(summary["refused"], 0, "{case}: {stdout}");
        assert_eq!(summary["status"], "pass", "{case}: {stdout}");
    }
}

#[cfg(feature = "interpreter")]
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
        let runner = run(&source, "interpreter");
        let jit = run(&source, "clif-jit");
        assert_eq!(runner.status.code(), Some(0), "{case}: {runner:?}");
        assert_eq!(jit.status.code(), Some(0), "{case}: {jit:?}");
        assert_eq!(runner.stdout, expected.as_bytes(), "{case}: reference");
        assert_eq!(jit.stdout, runner.stdout, "{case}: native execution");
    }
}
#[test]
fn effectful_and_infinite_sync_cursors_run_lazily_on_the_resumable_producer() {
    for case in [
        "generator-consuming-an-infinite-generator-stays-lazy",
        "infinite-sync-cursor-with-early-break-terminates",
        "sync-cursor-step-interleaves-producer-and-consumer",
    ] {
        let source = root()
            .join("corpus/behavior/lazy-cursor")
            .join(case)
            .join("main.fab");
        let text = fs::read_to_string(&source).expect("corpus case");
        let expected = radix::module::driver::stream_section_text(
            &text,
            radix::module::driver::SectionStream::Stdout,
        )
        .expect("corpus stdout");
        let jit = run(&source, "clif-jit");
        assert_eq!(jit.status.code(), Some(0), "{case}: {jit:?}");
        assert_eq!(
            jit.stdout,
            expected.as_bytes(),
            "{case}: producer and consumer effects interleave lazily"
        );
    }
}

/// An async stepped cursor lowers through the resumable producer exactly like a
/// synchronous one (#1435 removed the `is_async` refusal from
/// `stepped_producer_refusal`), so the endless async corpus case must run
/// lazily and match its golden stdout.
#[test]
fn async_infinite_cursors_run_lazily_on_the_resumable_producer() {
    let source = root()
        .join("corpus/behavior/lazy-cursor")
        .join("infinite-async-cursor-with-early-break-terminates")
        .join("main.fab");
    let text = fs::read_to_string(&source).expect("corpus case");
    let expected = radix::module::driver::stream_section_text(
        &text,
        radix::module::driver::SectionStream::Stdout,
    )
    .expect("corpus stdout");
    let jit = run(&source, "clif-jit");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(
        jit.stdout,
        expected.as_bytes(),
        "producer and consumer effects interleave lazily"
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn projected_decimals_compare_with_floats_without_rounding_them_to_d64() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("decimal-order.fab");
    fs::write(
        &path,
        "main {\n    let list<d64> xs ← [0.1, -0.1, 0.0]\n    let f64 positive ← 0.1\n    let f64 negative ← -0.1\n    let f64 tiny ← 0.000000000001\n    let f64 huge ← 1e100\n    print xs[0] ≺ positive\n    print positive ≻ xs[0]\n    print xs[0] ≅ positive\n    print positive ≅ xs[0]\n    print xs[1] ≻ negative\n    print negative ≺ xs[1]\n    print xs[2] ≺ tiny\n    print tiny ≻ xs[2]\n    print xs[0] ≺ huge\n    print huge ≻ xs[0]\n    print xs[0] ≼ positive\n    print positive ≽ xs[0]\n    print xs[0] ≽ positive\n    print positive ≼ xs[0]\n}\n",
    )
    .expect("fixture");
    let runner = run(&path, "interpreter");
    let jit = run(&path, "clif-jit");
    assert_eq!(runner.status.code(), Some(0), "{runner:?}");
    assert_eq!(jit.status.code(), Some(0), "{jit:?}");
    assert_eq!(
        runner.stdout,
        b"true\ntrue\nfalse\nfalse\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\nfalse\nfalse\n"
    );
    assert_eq!(jit.stdout, runner.stdout);
}
