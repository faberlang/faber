//! `faber run --target clif-jit`: the program is compiled in memory and run in
//! this process, with the same program stdout/stderr and exit status as the runner
//! and as a `--target clif` executable. Route-summary lines are reported separately
//! and excluded from the parity comparisons.
//!
//! Each case is compared against the runner (`faber run --device interpreter`);
//! the runner and the linked clif executable agree on these programs (see
//! `trap_text_parity_test.rs`), so agreement with the runner is agreement with
//! both without linking anything here. The refusal cases compare against
//! `faber build --target clif`, whose compile step is the same route.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(Stdio::null());
    command
}

#[derive(Debug)]
struct Outcome {
    stdout: String,
    stderr: String,
    status: Option<i32>,
}

fn outcome(command: &mut Command) -> Outcome {
    let output = command.output().expect("spawn faber");
    Outcome {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        status: output.status.code(),
    }
}

/// The code of the first rendered error header, or `None` when there is no coded error.
fn first_error_code(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        let rest = line.strip_prefix("error[")?;
        let (identity, _) = rest.split_once(']')?;
        Some(identity.split_once(':').map_or(identity, |(code, _)| code))
    })
}

fn has_diagnostic_identity(stderr: &str, identity: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(identity))
}

fn without_route_lines(stderr: &str) -> String {
    stderr
        .lines()
        .filter(|line| !line.starts_with("engine: ") && !line.starts_with("kernels: "))
        .map(|line| format!("{line}\n"))
        .collect()
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(format!("{name}.fab"));
    fs::write(&path, text).expect("write source");
    path
}

/// `(name, source, expected exit status)`: hello, arithmetic, a list loop, a
/// class instance, a decimal, a `main exit` status, and the traps that end the
/// run mid-program. The status is pinned so a source that fails to compile on
/// both engines cannot pass by agreeing on emptiness.
fn cases() -> Vec<(&'static str, &'static str, i32)> {
    vec![
        ("hello", "main {\n    print \"hello\"\n}\n", 0),
        (
            "arithmetic",
            "main {\n    let int a ← 7\n    let int b ← 5\n    let int c ← (a + b) / 2\n    print a * b + 3\n    print c\n    print 1.5 + 2.25\n}\n",
            0,
        ),
        (
            "list_loop",
            "main {\n    mut int total ← 0\n    let list<int> xs ← [1, 2, 3, 4]\n    for from xs let x {\n        total ← total + x\n    }\n    print total\n    print xs\n}\n",
            0,
        ),
        (
            "class_instance",
            "class Point {\n    let int x = 0\n    let int y = 0\n}\n\nmain {\n    let Point p ← Point { x = 3, y = 4 }\n    print p.x + p.y\n    print p\n}\n",
            0,
        ),
        (
            "d64",
            "main {\n    let d64 a ← 1.25\n    let d64 b ← 2.5\n    print a + b\n    print a * b\n}\n",
            0,
        ),
        ("exit_status", "main exit 3 {\n    print \"before\"\n}\n", 3),
        (
            "trap_index",
            "main {\n    let list<int> xs ← [10, 20, 30]\n    mut int n ← 9\n    print \"before\"\n    print xs[n]\n}\n",
            70,
        ),
        (
            "trap_d64_range",
            "main {\n    let d64 top ← 92233720368.54775807\n    print top\n    let d64 over ← top + 0.00000001\n}\n",
            70,
        ),
    ]
}

#[cfg(feature = "interpreter")]
#[cfg(feature = "device-runtime")]
#[test]
fn clif_jit_runs_ranked_host_tensor_iteration_without_a_device_session() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    for case in ["apud-rank3.fab", "apud-rank4.fab"] {
        let source = root.join("corpus/reference/keyword/itera").join(case);
        let runner = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .arg(&source),
        );
        let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
        assert_eq!(runner.status, Some(0), "{case}: runner: {runner:?}");
        assert!(
            !runner.stdout.is_empty(),
            "{case}: runner output is the oracle"
        );
        assert_eq!(jit.status, Some(0), "{case}: clif-jit: {jit:?}");
        assert_eq!(jit.stdout, runner.stdout, "{case}: clif-jit matches runner");
    }
}

#[cfg(feature = "interpreter")]
#[cfg(feature = "device-runtime")]
#[test]
fn clif_jit_scalar_tensor_value_iteration_matches_reference() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, element, tensor, values, expected) in [
        (
            "f32",
            "f32",
            "tf32[4]",
            "[1.25, -2.5, 0.0, 4.0]",
            "1.25\n-2.5\n0.0\n4.0\n",
        ),
        (
            "f64",
            "f64",
            "tf64[4]",
            "[1.25, -2.5, 0.0, 4.0]",
            "1.25\n-2.5\n0.0\n4.0\n",
        ),
        (
            "i32",
            "i32",
            "ti32[4]",
            "[-2147483648, -1, 0, 2147483647]",
            "-2147483648\n-1\n0\n2147483647\n",
        ),
        (
            "bool",
            "bool",
            "tensor<bool, [3]>",
            "[true, false, true]",
            "true\nfalse\ntrue\n",
        ),
    ] {
        let source = write(
            dir.path(),
            name,
            &format!(
                "main {{\n    let list<{element}> flat ← {values}\n    let {tensor} t ← flat ↦ {tensor}\n    for from t let x {{\n        print x\n    }}\n}}\n"
            ),
        );
        let runner = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .arg(&source),
        );
        let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
        assert_eq!(runner.status, Some(0), "{name}: {runner:?}");
        assert_eq!(runner.stdout, expected, "{name}: reference oracle");
        assert_eq!(jit.status, Some(0), "{name}: {jit:?}");
        assert_eq!(jit.stdout, runner.stdout, "{name}: scalar payload decode");
    }
}

#[cfg(feature = "interpreter")]
#[test]
fn clif_jit_kernel_free_program_keeps_compiling_with_reference_selection() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(dir.path(), "hello", "main { print \"hello\" }\n");
    let result = outcome(
        faber()
            .args(["run", "--target", "clif-jit", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(result.status, Some(0), "{result:?}");
    assert_eq!(result.stdout, "hello\n");
}

#[cfg(feature = "interpreter")]
#[cfg(feature = "device-runtime")]
#[test]
fn clif_jit_kernel_route_refuses_reference_without_a_device_session() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/device/cpu-proba-kernels");
    let result = outcome(
        faber()
            .args(["run", "--target", "clif-jit", "--device", "interpreter"])
            .arg(package),
    );
    assert_eq!(result.status, Some(64), "{result:?}");
    assert!(
        has_diagnostic_identity(
            &result.stderr,
            "error[PKG001:clif_jit_reference_kernel_device_unavailable]"
        ),
        "the refusal has a stable diagnostic identity: {result:?}"
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn clif_jit_matches_the_runner_on_stdout_stderr_and_status() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, text, status) in cases() {
        let source = write(dir.path(), name, text);
        let runner = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .arg(&source),
        );
        let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
        assert_eq!(runner.status, Some(status), "{name}: runner status");
        assert!(
            !runner.stdout.is_empty(),
            "{name}: the runner printed nothing"
        );
        assert_eq!(jit.stdout, runner.stdout, "{name}: stdout");
        assert_eq!(jit.status, runner.status, "{name}: exit status");
        let first = |text: &str| {
            text.lines()
                .find(|line| line.starts_with("error:"))
                .map(str::to_owned)
        };
        assert_eq!(
            first(&jit.stderr),
            first(&runner.stderr),
            "{name}: error line"
        );
    }
}

#[test]
fn clif_jit_boxes_byte_lists_as_numbers_and_round_trips_them() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "byte_valor",
        r#"+++ toml
locale = "la"

+++ faber
incipit {
    sit lista<b8> bytes ← |de ad|
    sit valor boxed ← bytes ↦ valor
    nota boxed
    sit lista<b8> empty ← vacua
    sit valor empty_boxed ← empty ↦ valor
    nota empty_boxed
    sit lista<b8> returned ← boxed ↦ lista<b8>
    nota returned
    sit b8 direct ← 222
    nota direct
}
"#,
    );
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    let expected = "[222, 173]\n[]\n[0xde, 0xad]\n0xde\n";
    assert_eq!(jit.status, Some(0), "clif-jit stderr: {}", jit.stderr);
    assert_eq!(
        jit.stdout, expected,
        "clif-jit output; stderr: {}",
        jit.stderr
    );
}

#[test]
fn clif_jit_runs_crypto_digest_in_a_catch_like_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "digest_catch",
        r#"import from "norma:crypto" crypto

main {
    let list<b8> data ← |61 62 63|
    do {
        let list<b8> digest_bytes ← crypto.digest<via sha256>(data)
        print digest_bytes.length()
    }
    catch err {
        print err
    }
}
"#,
    );
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    assert_eq!(jit.status, Some(0), "clif-jit: {jit:?}");
    assert_eq!(jit.stdout, "32\n", "digest and catch output");
}

#[test]
fn clif_jit_preserves_imported_failable_union_payloads() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "main",
        r#"import from "./flt" flt

import from "./proc" proc

fn run(string command) → string ⇥ flt.IoFault {
    return proc.exec_async(command)
}

fn probe(string command) → bool ⇥ flt.IoFault {
    return proc.exec_async(command) ≡ "proof-ok"
}

union BoundaryError {
    Wire {
        string detail
    }
}

@ conversion
fn from_io(flt.IoFault fault) → BoundaryError {
    return variant Wire { detail = flt.describe(fault) }
}

fn inspect(string command) → string ⇥ BoundaryError {
    return proc.exec_async(command)
}

fn inspect_local(string command) → string ⇥ BoundaryError {
    let string out ← run(command)
    return out
}

fn boundary(BoundaryError fault) → string {
    match fault {
        case Wire let detail {
            return "wire §"(detail)
        }
    }
}

main {
    do {
        print run("printf proof-ok")
        print proc.exec("printf proof-ok")
        print probe("printf proof-ok")
        print proc.exec_async("exit 3")
        print "unreachable"
    }
    catch err {
        print "caught: §"(flt.describe(err))
    }
    do {
        print run("exit 3")
        print "unreachable"
    }
    catch err {
        print "caught run: §"(flt.describe(err))
    }
    do {
        print inspect("printf proof-ok")
        print inspect_local("printf proof-ok")
        print inspect("exit 3")
        print "unreachable"
    }
    catch err {
        print "caught: §"(boundary(err))
    }
    do {
        print inspect_local("exit 3")
        print "unreachable"
    }
    catch err {
        print "caught local: §"(boundary(err))
    }
}
"#,
    );
    write(
        dir.path(),
        "proc",
        r#"import from "./flt" flt

@ conversion
fn io_fault(value raw) → flt.IoFault {
    return flt.io_fault_from(raw)
}

@ public
fn exec_async(string command) → string ⇥ flt.IoFault {
    return call 'processus:exsequetur' (command) ↦ string
}

@ public
fn exec(string command) → string ⇥ flt.IoFault {
    return call 'processus:exsequi' (command) ↦ string
}
"#,
    );
    write(
        dir.path(),
        "flt",
        r#"@ public
union IoFault {
    NotFound {
        string path
    },
    Io {
        string path
    }
}

fn text_at(value raw, string key) → string {
    let map<string, value> rec ← raw ↦ map<string, value> ⊥ empty
    if rec.has(key) {
        let value got ← rec[key]
        return got ↦ string ⊥ ""
    }
    return ""
}

@ public
@ conversion
fn io_fault_from(value raw) → IoFault {
    let string kind ← text_at(raw, "kind")
    let string p ← text_at(raw, "path")
    if kind ≡ "NotFound" then return variant NotFound { path = p }
    return variant Io { path = p }
}

@ public
fn describe(IoFault fault) → string {
    match fault {
        case NotFound let path {
            return "not-found §"(path)
        }
        case Io let path {
            return "io §"(path)
        }
    }
}
"#,
    );
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    let expected = "proof-ok\nproof-ok\ntrue\ncaught: io exit 3\ncaught run: io exit 3\nproof-ok\nproof-ok\ncaught: wire io exit 3\ncaught local: wire io exit 3\n";
    assert_eq!(jit.status, Some(0), "clif-jit: {jit:?}");
    assert_eq!(jit.stdout, expected, "imported error payload output");
}

#[cfg(feature = "interpreter")]
/// A lone `.fab` file that imports a sibling module runs on `clif-jit` with
/// the runner's output. The file is package-shaped — a single-file object
/// carries no linked sibling code, so the imported call would decline as
/// CODEGEN001 `external definition call` — so both routes link the import
/// graph through the package machinery.
#[test]
fn clif_jit_runs_an_importing_lone_file_like_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "main",
        "import from \"./auxilium\" auxilium\n\nmain {\n    print auxilium.saluta(\"Marcus\")\n}\n",
    );
    write(
        dir.path(),
        "auxilium",
        "@ public\nfn saluta(string nomen) → string {\n    return \"Salve, §!\"(nomen)\n}\n\nmain {}\n",
    );
    let runner = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    assert_eq!(runner.stdout, "Salve, Marcus!\n");
    assert_eq!(jit.stdout, runner.stdout, "stdout");
    assert_eq!(jit.status, runner.status, "exit status");
}

#[test]
fn clif_jit_refuses_what_clif_refuses_with_the_same_diagnostics() {
    // An unstepped (eager) cursor over a failable generator stays refused by name;
    // stepped failable-generator walks now lower.
    let dir = tempfile::tempdir().expect("scratch");
    let declined = write(
        dir.path(),
        "eager_failable_cursor",
        r#"fn gen(int n) generator → int ⇥ string {
    for exclusive n let i {
        if i ≡ 2 {
            throw "two"
        }
        yield i
    }
}

main {
    do {
        let _ items ← gen(5)
        for from items let x {
            print x
        }
    }
    catch e {
        print "caught §"(e)
    }
}
"#,
    );
    let built = outcome(
        faber()
            .args(["build", "--target", "clif", "--out-dir"])
            .arg(dir.path())
            .arg(&declined),
    );
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&declined));
    assert_ne!(built.status, Some(0), "clif must decline the exemplar");
    assert_eq!(
        first_error_code(&built.stderr),
        Some("CODEGEN001"),
        "unexpected clif refusal:\n{}",
        built.stderr
    );
    assert_eq!(jit.stdout, built.stdout);
    assert_eq!(
        without_route_lines(&jit.stderr),
        without_route_lines(&built.stderr)
    );
    assert_eq!(jit.status, built.status);
}

#[test]
fn clif_jit_builds_nothing_and_says_so_by_name() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(dir.path(), "hello", "main {\n    print \"hello\"\n}\n");
    for subcommand in ["build", "emit"] {
        let result = outcome(
            faber()
                .args([subcommand, "--target", "clif-jit"])
                .arg(&source),
        );
        assert_eq!(result.status, Some(64), "{subcommand}: usage status");
        assert!(
            result
                .stderr
                .contains("clif-jit runs in memory; use --target clif to build an executable"),
            "{subcommand}: {}",
            result.stderr
        );
    }
}

/// A CLI entry with a flag, a valued option, two operands and a rest list.
const CLI_PROGRAM: &str = "@ cli { name = \"cli-args\" }
@ option { binding = verbose, short = \"v\", long = \"verbose\", type = bool, description = \"Verbose mode\" }
@ option { binding = count, long = \"count\", type = int, description = \"Repeat count\" }
@ operand { type = string, binding = name, description = \"Name\" }
@ operand { type = int, binding = times, description = \"Times\" }
@ operand { rest = true, type = string, binding = files, description = \"Extra files\" }
main args args {
    print args.name
    print args.times * 2
    print args.verbose
    print args.count
    for from args.files let f {
        print f
    }
}
";

/// A CLI entry with a constant exit status.
const CLI_EXIT_PROGRAM: &str = "@ cli { name = \"cli-exit\" }
@ operand { type = int, binding = code, description = \"Code\" }
main args args exit 3 {
    print args.code
}
";

#[cfg(feature = "interpreter")]
/// `faber run --target clif-jit` binds a CLI entry's operands and options from the program
/// arguments exactly as the runner's package route does, and a bad operand ends the run with the
/// runner's own report and exit status rather than running with defaults.
#[cfg(feature = "device-runtime")]
#[test]
fn clif_jit_binds_cli_operands_and_options_like_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, text, runs) in [
        (
            "cli_args",
            CLI_PROGRAM,
            vec![
                (vec!["bob", "4"], 0),
                (vec!["bob", "4", "x", "y"], 0),
                (vec!["--verbose", "--count", "3", "bob", "4"], 0),
                (vec!["-v", "bob", "7", "z"], 0),
                (vec!["bob"], 1),
                (vec!["bob", "x"], 1),
                (vec!["--nope", "bob", "4"], 1),
                (vec![], 1),
            ],
        ),
        (
            "cli_exit",
            CLI_EXIT_PROGRAM,
            vec![(vec!["5"], 3), (vec!["nine"], 1), (vec![], 1)],
        ),
    ] {
        let source = write(dir.path(), name, text);
        for (arguments, status) in runs {
            let label = format!("{name} {arguments:?}");
            let runner = outcome(
                faber()
                    .args(["run", "--device", "interpreter"])
                    .arg(&source)
                    .arg("--")
                    .args(&arguments),
            );
            let jit = outcome(
                faber()
                    .args(["run", "--target", "clif-jit"])
                    .arg(&source)
                    .arg("--")
                    .args(&arguments),
            );
            assert_eq!(runner.status, Some(status), "{label}: runner status");
            assert_eq!(jit.stdout, runner.stdout, "{label}: stdout");
            assert_eq!(
                without_route_lines(&jit.stderr),
                without_route_lines(&runner.stderr),
                "{label}: stderr"
            );
            assert_eq!(jit.status, runner.status, "{label}: exit status");
            if status != 0 && name == "cli_args" {
                assert!(
                    runner.stdout.is_empty(),
                    "{label}: a bad operand must precede all output"
                );
            }
        }
    }
}

#[cfg(feature = "interpreter")]
/// The default engine runs a CLI entry on the JIT, where any interpreter landing is refused, and
/// completes with the bound operands.
#[cfg(feature = "device-runtime")]
#[test]
fn the_default_engine_runs_a_cli_entry_on_the_jit() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(dir.path(), "cli_args", CLI_PROGRAM);
    let ok = outcome(
        faber()
            .args(["run"])
            .arg(&source)
            .args(["--", "bob", "4", "x"]),
    );
    assert_eq!(ok.status, Some(0), "stderr: {}", ok.stderr);
    assert_eq!(ok.stdout, "bob\n8\nfalse\nnone\nx\n");
    assert!(
        !ok.stderr.contains("ENGINE001"),
        "no interpreter fallback: {}",
        ok.stderr
    );
    // A bad operand is the interpreter route's report, not a JIT fallback note or a default run.
    let bad = outcome(faber().args(["run"]).arg(&source).args(["--", "bob"]));
    let runner = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source)
            .args(["--", "bob"]),
    );
    assert_eq!(bad.stdout, runner.stdout);
    assert_eq!(
        without_route_lines(&bad.stderr),
        without_route_lines(&runner.stderr)
    );
    assert_eq!(bad.status, runner.status);
}

/// `(name, source, expected exit status)` for the open-data and text conversions the JIT runs
/// natively: a `value` map read back out, `valor` read as `json` and back, a `valor` list copied
/// out, a text parsed into an unbounded integer, a raw 64-bit pattern read as `u64` where every
/// derived value stays exact (the `finite` idiom: shift, mask, compare), and a bounded literal
/// read as a byte list, and `wrapping<u64>` words. Each source includes the conversion's failure
/// paths (the `⊥` recovery and the fatal report).
fn conversion_cases() -> Vec<(&'static str, &'static str, i32)> {
    vec![
        (
            "value_map_get",
            r#"main {
    mut map<string, value> m ← empty
    m.put("n", 7 ↦ value)
    m.put("t", "s" ↦ value)
    let value n ← m.get("n")
    print n is int
    print n
    let value t ← m.get("t")
    print t is string
    print t
    let value missing ← m.get("q")
    print missing is int
    mut list<value> xs ← empty
    xs.append(7 ↦ value)
    let value x ← xs[0]
    print x is int
}
"#,
            0,
        ),
        (
            "valor_as_json",
            r#"main {
    mut map<string, value> m ← empty
    m.put("n", 7 ↦ value)
    m.put("f", 2.5 ↦ value)
    let value doc ← m ↦ value
    let json wire ← doc ↦ json
    let value back ← wire ↦ value
    print back is map<string, value>
    let map<string, value> fields ← back ↦ map<string, value> ⊥ empty
    print fields.length()
    let value scalar ← 5 ↦ value
    let json fallback ← scalar ↦ json ⊥ wire
    let value again ← fallback ↦ value
    print again is map<string, value>
    mut map<string, value> bad ← empty
    bad.put("x", (0.0 / 0.0) ↦ value)
    let value broken ← bad ↦ value
    let json nothing ← broken ↦ json ⊥ wire
    let value seen ← nothing ↦ value
    let map<string, value> kept ← seen ↦ map<string, value> ⊥ empty
    print kept.length()
    print "before"
    let json unreachable ← scalar ↦ json
    print unreachable ↦ value
    print "after"
}
"#,
            65,
        ),
        (
            "valor_as_list",
            r#"main {
    mut list<value> xs ← empty
    xs.append(1 ↦ value)
    xs.append("two" ↦ value)
    xs.append(3.5 ↦ value)
    let value doc ← xs ↦ value
    mut list<value> copy ← doc ↦ list<value> ⊥ empty
    print copy.length()
    copy.append(4 ↦ value)
    print copy.length()
    let list<value> again ← doc ↦ list<value> ⊥ empty
    print again.length()
    let value first ← again[0]
    print first is int
    let value scalar ← 5 ↦ value
    let list<value> missing ← scalar ↦ list<value> ⊥ empty
    print missing.length()
    print "before"
    let list<value> strict ← scalar ↦ list<value>
    print strict.length()
}
"#,
            65,
        ),
        (
            "valor_as_bytes",
            r#"fn bytes_of(value body) → list<b8> {
    let list<b8> raw ← body ↦ list<b8> ⊥ ||
    return raw
}

main {
    mut list<value> good ← empty
    good.append(104 ↦ value)
    good.append(105 ↦ value)
    good.append(255 ↦ value)
    let value ok ← good ↦ value
    print bytes_of(ok)
    mut list<value> big ← empty
    big.append(104 ↦ value)
    big.append(256 ↦ value)
    let value too_big ← big ↦ value
    print bytes_of(too_big)
    mut list<value> mixed ← empty
    mixed.append("x" ↦ value)
    let value odd ← mixed ↦ value
    print bytes_of(odd)
    print bytes_of("text" ↦ value)
    mut list<value> negative ← empty
    negative.append(-1 ↦ value)
    let value below ← negative ↦ value
    print bytes_of(below)
    print "before"
    let list<b8> fatal ← too_big ↦ list<b8>
    print fatal
    print "after"
}
"#,
            65,
        ),
        (
            "struct_as_json",
            r#"@ json
class Inner {
    mut string value
}

@ json
class Outer {
    mut int n
    mut float f
    mut bool ok
    mut string name
    mut Inner inner
}

fn build(float f) → json ⇥ string {
    let Outer outer ← Outer { n = 7, f = f, ok = true, name = "wide", inner = Inner { value = "deep" } }
    return outer ↦ json
}

fn show(json doc) → void {
    let value as_value ← doc ↦ value
    let map<string, value> fields ← as_value ↦ map<string, value> ⊥ empty
    print fields.length()
    let value n ← fields.get("n")
    print n is int
    print n ↦ int ⊥ -1
    let value f ← fields.get("f")
    print f ↦ float ⊥ -1.0
    let value ok ← fields.get("ok")
    print ok ↦ bool ⊥ false
    let value name ← fields.get("name")
    print name ↦ string ⊥ "?"
    let value inner ← fields.get("inner")
    let map<string, value> inner_fields ← inner ↦ map<string, value> ⊥ empty
    print inner_fields.length()
    let value deep ← inner_fields.get("value")
    print deep ↦ string ⊥ "?"
}

main {
    do {
        show(build(2.5))
        print "rescue"
        let json fallback ← build(0.0 / 0.0) ⊥ build(1.5)
        show(fallback)
    }
    catch err {
        print "caught " + err
    }
    print "before"
    let json fatal ← Outer { n = 1, f = 0.0 / 0.0, ok = false, name = "nan", inner = Inner { value = "x" } } ↦ json
    show(fatal)
    print "after"
}
"#,
            65,
        ),
        (
            "conversion_into_an_optional_slot",
            r#"fn parse_int(string raw) → int ∪ none {
    do {
        return raw ↦ int
    }
    catch err {
        return null
    }
}

fn parse_float(string raw) → float ∪ none {
    return raw ↦ float ⊥ 0.5
}

main {
    print parse_int("40") coalesce -1
    print parse_int("zz") coalesce -1
    let int ∪ none maybe ← parse_int("7")
    print maybe coalesce -1
    print parse_float("2.25") coalesce -1.0
    print parse_float("x") coalesce -1.0
}
"#,
            0,
        ),
        (
            "conversion_failure_in_a_non_text_channel",
            r#"enum Bad {
    Oops
}

fn read(list<u8> bytes, int offset) → int ⇥ Bad {
    reject offset ≺ 0 throw Bad.Oops
    let list<b8> window ← bytes[offset‥offset + 3] ↦ list<b8>
    return window ↦ u64 via le ↦ int ⊥ 0
}

main {
    let list<u8> bytes ← [1, 2, 3, 4, 5, 6, 7, 8, 9]
    print "start"
    do {
        print read(bytes, 0)
        print "unreachable"
    }
    catch err {
        print "not caught"
    }
    print "after"
}
"#,
            70,
        ),
        (
            "text_to_inf",
            r#"fn parse(string token) → inf ⇥ string {
    return token ↦ inf
}

main {
    do {
        print parse("12345")
        print parse("-123456789012345678901234567890")
        print parse("+42")
        print "ff" ↦ inf via hex
        print "101" ↦ inf via bin
        print "777" ↦ inf via oct
        let inf big ← parse("99999999999999999999")
        print big + 1
        print "x1" ↦ inf ⊥ 7
        print "" ↦ inf ⊥ 8
        print "before"
        print parse("12x")
        print "after"
    }
    catch err {
        print "caught " + err
    }
    print "-" ↦ inf
}
"#,
            65,
        ),
        (
            "bit_pattern_as_u64_stays_exact",
            r#"fn finite_f64(f64 number) → bool {
    let u64 bits ← (number ↦ b64) ↦ u64
    let u64 exponent ← bits ⇒ 52 ∧ 2047 ∷ u64
    return exponent ≢ 2047 ∷ u64
}

fn negative(f64 number) → bool {
    let u64 bits ← (number ↦ b64) ↦ u64
    let u64 top ← bits ⇒ 63
    return top ≡ 1 ∷ u64
}

fn same_sign(f64 a, f64 b) → bool {
    let u64 left ← (a ↦ b64) ↦ u64
    let u64 right ← (b ↦ b64) ↦ u64
    let u64 mixed ← left ⊻ right
    let u64 top ← mixed ⇒ 63
    return top ≡ 0 ∷ u64
}

fn mantissa_zero(f64 number) → bool {
    let u64 bits ← (number ↦ b64) ↦ u64
    mut u64 rest ← bits
    rest ← rest ∧ 4503599627370495 ∷ u64
    return rest ≡ 0 ∷ u64
}

fn finite_f32(f32 value) → bool {
    let u32 raw_bits ← (value ↦ b32) ↦ u32
    let u32 exponent_bits ← raw_bits ⇒ 23 ∧ 255 ∷ u32
    return exponent_bits ≢ 255 ∷ u32
}

main {
    let list<f64> samples ← [0.0, -0.0, 1.5, -1.5, 1.0e300, -1.0e300, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0, 5.0e-324]
    for from samples let x {
        print finite_f64(x)
        print negative(x)
        print mantissa_zero(x)
        print same_sign(x, 2.0)
    }
    print finite_f32(1.5)
    print finite_f32(-3.0e38)
}
"#,
            0,
        ),
        (
            "bounded_literal_as_bytes",
            r#"fn control(int code) → string {
    let list<b8> units ← [code] ↦ list<b8>
    return units ↦ string ⊥ ""
}

main {
    let list<b8> bell ← [8] ↦ list<b8>
    print bell
    let string text ← bell ↦ string ⊥ ""
    print text.length()
    let list<b8> letters ← [65, 66, 67] ↦ list<b8>
    print letters
    let string word ← letters ↦ string ⊥ ""
    print word
    print control(10).length()
    print control(300).length()
}
"#,
            0,
        ),
        (
            "byte_list_as_u64_stays_exact",
            r#"fn count(list<b8> window) → int {
    return window ↦ u64 via le ↦ int ⊥ 0
}

fn top_bit(list<b8> window) → bool {
    let u64 n ← window ↦ u64 via le
    let u64 top ← n ⇒ 63
    return top ≡ 1 ∷ u64
}

main {
    let list<b8> one ← [1, 0, 0, 0, 0, 0, 0, 0] ↦ list<b8>
    let list<b8> mid ← [0, 0, 0, 0, 1, 0, 0, 0] ↦ list<b8>
    let list<b8> edge ← [255, 255, 255, 255, 255, 255, 255, 127] ↦ list<b8>
    let list<b8> big ← [255, 255, 255, 255, 255, 255, 255, 255] ↦ list<b8>
    let list<b8> sign ← [0, 0, 0, 0, 0, 0, 0, 128] ↦ list<b8>
    print count(one)
    print count(mid)
    print count(edge)
    print count(big)
    print count(sign)
    print top_bit(one)
    print top_bit(edge)
    print top_bit(big)
    print top_bit(sign)
    let list<b8> ordered ← [1, 2, 3, 4, 5, 6, 7, 8] ↦ list<b8>
    let int network ← ordered ↦ u64 via be ↦ int ⊥ 0
    print network
    let list<b8> short ← [1, 2] ↦ list<b8>
    print "before"
    print count(short)
    print "after"
}
"#,
            65,
        ),
        (
            "integer_lists_widen_by_copy",
            r#"main {
    mut list<u8> bytes ← empty
    bytes.append(7)
    bytes.append(200)
    bytes.append(255)
    let list<int> wide ← bytes ↦ list<int>
    mut int total ← 0
    for from wide let x {
        total ← total + x
    }
    print total
    print wide.length()
    mut list<i8> small ← empty
    small.append(-3)
    small.append(100)
    let list<int> signed ← small ↦ list<int>
    print signed[0]
    print signed[1]
    mut list<i32> mids ← empty
    mids.append(-70000)
    let list<int> back ← mids ↦ list<int>
    print back[0]
    mut list<int> grown ← bytes ↦ list<int>
    grown.append(1000)
    print grown.length()
    print bytes.length()
}
"#,
            0,
        ),
        // A `wrapping<u64>` is the full unsigned pattern in an `i64`: constants above
        // `i64::MAX`, SplitMix-style mixing, unsigned order, division, remainder and shifts,
        // exact conversions out (unbounded integer, a narrower word, a range-checked `int`) and
        // wrapping conversions in (a negative `int`).
        (
            "wrapping_u64_words",
            r#"const wrapping<u64> GAMMA = 11400714819323198485

const wrapping<u64> MULT1 = 13787848793156543929

fn mix(wrapping<u64> z0) → wrapping<u64> {
    mut wrapping<u64> z ← z0 + GAMMA
    z ← z ⊻ z ⇒ 30
    z ← z * MULT1
    z ← z ⊻ z ⇒ 27
    return z ⊻ z ⇒ 31
}

fn wmod(wrapping<u64> h, int m) → int {
    let inf r ← (h ↦ inf) % (m ↦ inf)
    return r ↦ int ⊥ 0
}

fn low_byte(wrapping<u64> h) → int {
    return (h ↦ wrapping<u8>) ↦ int
}

fn as_int(wrapping<u64> h) → int {
    return h ↦ int ⊥ -1
}

main {
    let wrapping<u64> t ← 5 ↦ wrapping<u64>
    let wrapping<u64> h ← mix(t)
    print h
    print wmod(h, 1000)
    print low_byte(h)
    print h ≻ GAMMA
    print GAMMA ≺ h
    print h ≽ h
    print MULT1 ≻ GAMMA
    print GAMMA ≢ MULT1
    let int back ← 0 - 7
    let wrapping<u64> neg ← back ↦ wrapping<u64>
    print neg
    print neg ↦ inf
    print as_int(neg)
    print as_int(t)
    let wrapping<u64> half ← GAMMA / 2
    print half
    let wrapping<u64> third ← GAMMA / 3
    print third
    let wrapping<u64> rest ← GAMMA % 1000
    print rest
    let wrapping<u64> top ← GAMMA ⇒ 60
    print top
    let wrapping<u64> shifted ← (GAMMA ⇒ 4) ⇐ 4
    print shifted
    let wrapping<u64> gone ← GAMMA ⇒ 64
    print gone
    let wrapping<u64> inverse ← ¬ t
    print inverse
    let wrapping<u64> below ← t - GAMMA
    print below
    let wrapping<u64> product ← GAMMA * MULT1
    print product
    let wrapping<u64> compound ← (GAMMA ⊻ GAMMA ⇒ 30) * MULT1
    print compound
    let wrapping<u64> low ← GAMMA ∧ 255
    print low
    let wrapping<u64> flipped ← (GAMMA ∨ 1) ⊻ GAMMA
    print flipped
    mut wrapping<u64> acc ← 0 ↦ wrapping<u64>
    for range 0 ‥ 5 let k {
        acc ← acc + GAMMA
    }
    print acc
    let wrapping<u64> widest ← GAMMA ↦ wrapping<u64>
    print widest ↦ inf
    let wrapping<u64> narrowed ← 70000 ↦ wrapping<u64>
    let int small ← (narrowed ↦ wrapping<u8>) ↦ int
    print small
    let int whole ← narrowed ↦ int
    print whole
    mut list<wrapping<u64>> words ← empty
    words.append(GAMMA)
    words.append(t)
    print words[0] ≻ words[1]
}
"#,
            0,
        ),
        // The failable form of the same read, as modern library code writes it: inside a
        // `do`/`catch`, with no `⊥`, each conversion is an outlined helper whose failure takes
        // the catch. The `u64` crosses the helper boundary as its pattern, so a value above
        // `i64::MAX` reaches the range-checked conversion exactly and fails there, in range
        // (zero, one, `i64::MAX`), out of range (`2^63`, `2^64 - 1`) and of the wrong length.
        (
            "failable_u64_read_in_a_catch",
            r#"union Bad {
    @ shared
    string message

    BadBounds,
    BadWire
}

fn decode_u64(list<b8> window) → int ⇥ Bad {
    do {
        return window ↦ u64 via le ↦ int
    }
    catch err {
        throw variant BadBounds { message = "exceeds" }
    }
}

fn show(list<b8> window) → void {
    do {
        let int value ← decode_u64(window)
        print value
    }
    catch err {
        print "failed"
    }
}

main {
    show([1, 0, 0, 0, 0, 0, 0, 0] ↦ list<b8>)
    show([255, 255, 255, 255, 255, 255, 255, 127] ↦ list<b8>)
    show([0, 0, 0, 0, 0, 0, 0, 128] ↦ list<b8>)
    show([255, 255, 255, 255, 255, 255, 255, 255] ↦ list<b8>)
    show([1, 2, 3] ↦ list<b8>)
}
"#,
            0,
        ),
        // The same chain with the failure text observable: a catch that rethrows what it caught,
        // two readers of one window, and both byte orders.
        (
            "failable_u64_read_failure_text",
            r#"union Bad {
    @ shared
    string message

    BadBounds,
    BadWire
}

fn decode_u64(list<b8> window) → int ⇥ Bad {
    do {
        return window ↦ u64 via le ↦ int
    }
    catch err {
        throw variant BadBounds { message = err }
    }
}

fn decode_big(list<b8> window) → int ⇥ Bad {
    do {
        let int value ← window ↦ u64 via be ↦ int
        return value
    }
    catch err {
        throw variant BadWire { message = err }
    }
}

fn show(list<b8> window) → void {
    do {
        let int value ← decode_u64(window)
        print value
        let int other ← decode_big(window)
        print other
    }
    catch err {
        print err.message
    }
}

main {
    show([1, 0, 0, 0, 0, 0, 0, 128] ↦ list<b8>)
    show([255, 255, 255, 255, 255, 255, 255, 127] ↦ list<b8>)
    show([0, 0, 0, 0, 0, 0, 0, 128] ↦ list<b8>)
    show([255, 255, 255, 255, 255, 255, 255, 255] ↦ list<b8>)
    show([1, 2, 3] ↦ list<b8>)
    show([0, 0, 0, 0, 0, 0, 0, 1] ↦ list<b8>)
    show([1, 0, 0, 0, 0, 0, 0, 0] ↦ list<b8>)
}
"#,
            0,
        ),
        // A conversion failing in a function whose alternate exit is `unknown` (the open-data
        // channel) carries its text there, for a text parse and for the `u64` read alike.
        (
            "conversion_failure_in_an_unknown_channel",
            r#"fn to_number(string token) → int ⇥ unknown {
    return token ↦ int
}

fn lookup(list<b8> window) → int ⇥ unknown {
    return window ↦ u64 via le ↦ int
}

main {
    do {
        print to_number("12")
        print to_number("x1")
        print "unreachable"
    }
    catch err {
        print err
    }
    do {
        print lookup([1, 0, 0, 0, 0, 0, 0, 0] ↦ list<b8>)
        print lookup([0, 0, 0, 0, 0, 0, 0, 128] ↦ list<b8>)
        print "unreachable"
    }
    catch err {
        print err
    }
}
"#,
            0,
        ),
        // A difference below the exact interval is not a wrapped word until a store: the
        // expression traps in its own right, as it does on the runner.
        (
            "wrapping_u64_exact_range_trap",
            r#"const wrapping<u64> GAMMA = 11400714819323198485

main {
    let wrapping<u64> t ← 5 ↦ wrapping<u64>
    print t
    print t - GAMMA
}
"#,
            70,
        ),
    ]
}

#[cfg(feature = "interpreter")]
#[test]
fn clif_jit_open_data_and_text_conversions_match_the_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    for (name, text, status) in conversion_cases() {
        let source = write(dir.path(), name, text);
        let runner = outcome(
            faber()
                .args(["run", "--device", "interpreter"])
                .arg(&source),
        );
        let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
        assert_eq!(runner.status, Some(status), "{name}: runner status");
        assert!(
            !runner.stdout.is_empty(),
            "{name}: the runner printed nothing: {}",
            runner.stderr
        );
        assert_eq!(jit.stdout, runner.stdout, "{name}: stdout");
        assert_eq!(jit.status, runner.status, "{name}: exit status");
        let first = |text: &str| {
            text.lines()
                .find(|line| line.starts_with("error:"))
                .map(str::to_owned)
        };
        assert_eq!(
            first(&jit.stderr),
            first(&runner.stderr),
            "{name}: error line"
        );
    }
}

#[cfg(feature = "interpreter")]
#[test]
fn clif_jit_scalar_to_map_mismatch_uses_recovery_before_unboxing() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "valor_scalar_to_map_recovery",
        "main {\n    let value scalar ← 7 ↦ value\n    mut map<string, int> fallback ← empty\n    fallback.put(\"fallback\", 11)\n    let map<string, int> recovered ← scalar ↦ map<string, int> ⊥ fallback\n    print recovered.get(\"fallback\") coalesce 0\n}\n",
    );
    let runner = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(runner.status, Some(0), "runner: {}", runner.stderr);
    assert_eq!(runner.stdout, "11\n");

    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    assert_eq!(jit.status, Some(0), "CLIF JIT: {}", jit.stderr);
    assert_eq!(jit.stdout, runner.stdout);
}

#[cfg(feature = "interpreter")]
/// A byte list read as `u64` preserves every bit, including the high bit; the runner, explicit
/// CLIF JIT route, and default engine print the same unsigned value.
#[test]
fn a_byte_list_read_as_u64_matches_runner_above_signed_range() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "narrowed_bytes",
        "main {\n    print \"before\"\n    let list<b8> raw ← [255, 255, 255, 255, 255, 255, 255, 255] ↦ list<b8>\n    let u64 n ← raw ↦ u64 via le\n    print n\n}\n",
    );
    let runner = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(runner.status, Some(0), "{}", runner.stderr);
    assert_eq!(runner.stdout, "before\n18446744073709551615\n");
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    assert_eq!(jit.status, Some(0), "{}", jit.stderr);
    assert_eq!(jit.stdout, runner.stdout);
    let default = outcome(faber().arg("run").arg(&source));
    assert_eq!(default.status, Some(0), "{default:?}");
    assert_eq!(default.stdout, runner.stdout);
}

#[cfg(feature = "interpreter")]
/// A raw 64-bit pattern read as `u64` preserves its unsigned value through CLIF JIT.
#[test]
fn a_bit_pattern_read_as_u64_matches_runner_above_signed_range() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "narrowed",
        "main {\n    print \"before\"\n    let f64 x ← -2.5\n    let u64 n ← (x ↦ b64) ↦ u64\n    print n\n}\n",
    );
    let runner = outcome(
        faber()
            .args(["run", "--device", "interpreter"])
            .arg(&source),
    );
    assert_eq!(runner.status, Some(0), "{}", runner.stderr);
    assert_eq!(runner.stdout, "before\n13836183955189006336\n");
    let jit = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&source));
    assert_eq!(jit.status, Some(0), "{}", jit.stderr);
    assert_eq!(jit.stdout, runner.stdout);
    let default = outcome(faber().arg("run").arg(&source));
    assert_eq!(default.status, Some(0), "{default:?}");
    assert_eq!(default.stdout, runner.stdout);
}

#[test]
fn failable_scalar_arithmetic_methods_report_on_error_channel_while_operators_die() {
    let dir = tempfile::tempdir().expect("scratch");
    let caught_and_propagated = write(
        dir.path(),
        "failable_scalar_arith",
        r#"+++
locale = "en"
+++
fn prop_div(int a, int b) → int ⇥ string {
    return a.divided(b)
}
fn prop_mod(int a, int b) → int ⇥ string {
    return a.modulo(b)
}
fn prop_pow(int a, int b) → int ⇥ string {
    return a.power(b)
}
fn prop_shl(int a, int b) → int ⇥ string {
    return a.shifted_left(b)
}
fn prop_shr(int a, int b) → int ⇥ string {
    return a.shifted_right(b)
}
main {
    do { let int ? ← prop_div(10, 0) } catch e { print "div_prop" }
    do { let int ? ← prop_mod(10, 0) } catch e { print "mod_prop" }
    do {
        let int n ← -1
        let int ? ← prop_pow(2, n)
    } catch e { print "pow_neg_prop" }
    do { let int ? ← prop_pow(2, 63) } catch e { print "pow_over_prop" }
    do {
        let int n ← -1
        let int ? ← prop_shl(1, n)
    } catch e { print "shl_neg_prop" }
    do { let int ? ← prop_shl(1, 63) } catch e { print "shl_over_prop" }
    do {
        let int n ← -1
        let int ? ← prop_shr(8, n)
    } catch e { print "shr_neg_prop" }

    mut int x ← 10
    do { x.divide(0) } catch e { print "div_mut" }
    print x
    do { x.modulo_assign(0) } catch e { print "mod_mut" }
    print x
    do {
        let int n ← -1
        x.shift_left(n)
    } catch e { print "shl_neg_mut" }
    print x
    do { x.shift_left(63) } catch e { print "shl_over_mut" }
    print x
    do {
        let int n ← -1
        x.shift_right(n)
    } catch e { print "shr_neg_mut" }
    print x
}
"#,
    );
    let expected = "\
div_prop
mod_prop
pow_neg_prop
pow_over_prop
shl_neg_prop
shl_over_prop
shr_neg_prop
div_mut
10
mod_mut
10
shl_neg_mut
10
shl_over_mut
10
shr_neg_mut
10
";
    let jit = outcome(
        faber()
            .args(["run", "--target", "clif-jit"])
            .arg(&caught_and_propagated),
    );
    assert_eq!(jit.status, Some(0), "{}", jit.stderr);
    assert_eq!(jit.stdout, expected);

    let unhandled = write(
        dir.path(),
        "failable_scalar_unhandled",
        "+++\nlocale = \"en\"\n+++\nmain {\n    print 10.divided(0)\n}\n",
    );
    let unhandled_jit = outcome(
        faber()
            .args(["run", "--target", "clif-jit"])
            .arg(&unhandled),
    );
    assert_ne!(
        unhandled_jit.status,
        Some(0),
        "unhandled divided(0) must trap"
    );

    let operator_div = write(
        dir.path(),
        "operator_div_dies",
        "+++\nlocale = \"en\"\n+++\nmain {\n    do { print (10 / 0) } catch e { print \"caught\" }\n}\n",
    );
    let op_div_jit = outcome(
        faber()
            .args(["run", "--target", "clif-jit"])
            .arg(&operator_div),
    );
    assert_ne!(
        op_div_jit.status,
        Some(0),
        "glyph `/` must still die even inside do/catch"
    );
    assert!(!op_div_jit.stdout.contains("caught"));

    let operator_shl = write(
        dir.path(),
        "operator_shl_dies",
        "+++\nlocale = \"en\"\n+++\nmain {\n    let int n ← -1\n    do { print (1 ⇐ n) } catch e { print \"caught\" }\n}\n",
    );
    let op_shl_jit = outcome(
        faber()
            .args(["run", "--target", "clif-jit"])
            .arg(&operator_shl),
    );
    assert_ne!(
        op_shl_jit.status,
        Some(0),
        "glyph `⇐` must still die even inside do/catch"
    );
    assert!(!op_shl_jit.stdout.contains("caught"));
}

#[test]
fn clif_cross_package_field_walk_template_instantiates_two_record_shapes() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let library_home = dir.path().join("libs");
    fs::create_dir_all(library_home.join("campi/src")).expect("create campi src");
    fs::write(
        library_home.join("campi/faber.toml"),
        r#"
[package]
name = "campi"
version = "0.1.0"
edition = "balbus"

[library]
provider = "campi"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[locale]
locale = "en"
"#,
    )
    .expect("write campi manifest");
    fs::write(
        library_home.join("campi/src/walk.fab"),
        r#"+++
locale = "en"
+++
@ public { }
fn sum_ints<T>(T value) → int {
    mut int total ← 0
    for from value at [k] let v {
        match v {
            case int as n {
                total ← total + n
            }
            default { }
        }
    }
    return total
}
"#,
    )
    .expect("write campi walk.fab");

    let app = dir.path().join("app");
    fs::create_dir_all(app.join("src")).expect("create app src");
    fs::write(
        app.join("faber.toml"),
        r#"
[package]
name = "app"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write app manifest");
    fs::write(
        app.join("src/main.fab"),
        r#"+++
locale = "en"
+++
import from "campi:walk" walk

main {
    let record<a: int, b: int> r1 ← record<a: int, b: int> { a = 10, b = 20 }
    let record<x: int, label: string, y: int> r2 ← record<x: int, label: string, y: int> { x = 5, label = "ok", y = 7 }
    print walk.sum_ints(r1)
    print walk.sum_ints(r2)
}
"#,
    )
    .expect("write app main.fab");

    let jit = outcome(
        faber()
            .args(["run", "--target", "clif-jit", "--library-home"])
            .arg(&library_home)
            .arg(&app),
    );
    assert_eq!(jit.status, Some(0), "{}", jit.stderr);
    assert_eq!(jit.stdout, "30\n12\n");
}

#[test]
fn clif_jit_run_and_test_agree_on_member_imported_generic_class_inferred_return() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = dir.path().join("app");
    fs::create_dir_all(app.join("src")).expect("create app src");
    fs::write(
        app.join("faber.toml"),
        r#"
[package]
name = "app"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write app manifest");
    fs::write(
        app.join("src/state.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class SessionState<size C, size W, size KVD> {
    mut int step_count
}

@ public
class SessionBranch<size C, size W, size KVD> {
    let int snap
}

@ public
fn from_schedule<size C, size W, size KVD>() → SessionState<size C, size W, size KVD> {
    return SessionState { step_count = C + W + KVD }
}

@ public
fn branch<size C, size W, size KVD>(SessionState<size C, size W, size KVD> base) → SessionBranch<size C, size W, size KVD> {
    return SessionBranch { snap = base.step_count }
}

@ public
fn commit_prefix<size C, size W, size KVD>(mut SessionState<size C, size W, size KVD> base, SessionBranch<size C, size W, size KVD> br) → int {
    base.step_count ← br.snap + 1
    return base.step_count
}
"#,
    )
    .expect("write state.fab");
    fs::write(
        app.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./state" let { SessionBranch, SessionState, branch, commit_prefix, from_schedule }

main {
    mut _ sess ← from_schedule<size 4, size 8, size 4>()
    let _ br ← branch(sess)
    print commit_prefix(mut sess, br)
}

+++ faber test

import from "./state" let { SessionBranch, SessionState, branch, commit_prefix, from_schedule }

test "member imported generic class inferred return" {
    mut _ sess ← from_schedule<size 4, size 8, size 4>()
    let _ br ← branch(sess)
    let int got ← commit_prefix(mut sess, br)
    assert got ≡ 17
}
"#,
    )
    .expect("write main.fab");

    let run = outcome(faber().args(["run", "--target", "clif-jit"]).arg(&app));
    assert_eq!(run.status, Some(0), "{}", run.stderr);
    assert_eq!(run.stdout, "17\n");

    let test = outcome(faber().arg("test").arg(&app));
    assert_eq!(test.status, Some(0), "{}", test.stderr);
}

#[cfg(feature = "device-runtime")]
#[test]
fn clif_jit_runs_optional_tensor_generic_class_and_param_on_cpu() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    for (case, expected_stdout) in [
        ("optional-tensor-generic-class.fab", "5.0\n5.0\n6.0\n7.0\n"),
        ("optional-tensor-generic-param.fab", "10.0\n20.0\n"),
    ] {
        let source = root.join("corpus/reference/kernel").join(case);
        let jit = outcome(
            faber()
                .args(["run", "--target", "clif-jit", "--device", "cpu"])
                .arg(&source),
        );
        assert_eq!(jit.status, Some(0), "{case} (cpu): {jit:?}");
        assert_eq!(jit.stdout, expected_stdout, "{case} (cpu) stdout");
    }
}

#[cfg(all(target_os = "macos", feature = "mir-metal"))]
#[test]
fn clif_jit_runs_optional_tensor_generic_class_and_param_on_metal() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    for (case, expected_stdout) in [
        ("optional-tensor-generic-class.fab", "5.0\n5.0\n6.0\n7.0\n"),
        ("optional-tensor-generic-param.fab", "10.0\n20.0\n"),
    ] {
        let source = root.join("corpus/reference/kernel").join(case);
        let jit = outcome(
            faber()
                .args(["run", "--target", "clif-jit", "--device", "metal"])
                .arg(&source),
        );
        assert_eq!(jit.status, Some(0), "{case} (metal): {jit:?}");
        assert_eq!(jit.stdout, expected_stdout, "{case} (metal) stdout");
    }
}
