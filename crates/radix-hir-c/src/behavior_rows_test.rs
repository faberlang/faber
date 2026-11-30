//! Verdicts for the borrow/own tensor-parameter behavior rows on the C target.
//! The corpus runner re-checks every row per target on the timers; these tests
//! pin the same oracle in-crate: each accepted row of the three directories
//! emits a C program that builds and runs, and the kernel-write row keeps the
//! grid-plan refusal instead of a C gap.
//!
//! The corpus route for a `check_only` row still builds and runs it
//! (`external.rs`: "emission alone cannot establish an unexpected execution
//! pass"), so a row whose generated C does not compile or exits non-zero would
//! fail there; `run_c_output` reproduces those two phases.

use crate::test_support::{inline, program, rejected_construct, run_c_code, run_c_output};

/// Read one corpus row's `+++ faber` body and re-wrap it with English frontmatter.
fn row_source(directory: &str, case: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../corpus/behavior/{directory}/{case}/main.fab"));
    let source = std::fs::read_to_string(&path).expect("the corpus row is in the repository");
    let body = source
        .split_once("+++ faber\n")
        .map_or(source.as_str(), |(_, body)| body);
    inline(body)
}

/// One corpus row's `+++ faber` body and its declared `+++ text stdout` oracle.
fn row_source_and_oracle(directory: &str, case: &str) -> (String, String) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../corpus/behavior/{directory}/{case}/main.fab"));
    let source = std::fs::read_to_string(&path).expect("the corpus row is in the repository");
    let (_, body_and_oracle) = source
        .split_once("+++ faber\n")
        .expect("the corpus row has a Faber source section");
    let (body, oracle) = body_and_oracle
        .split_once("\n+++ text stdout\n")
        .expect("the corpus row declares its stdout");
    (inline(body), oracle.to_owned())
}

/// The declared fill postures through the corpus runner's own oracle: the C
/// program of each `tensor-fill-posture` row prints exactly what the row declares,
/// so the default runner (`faber run` on the same sources) and C agree.
#[test]
fn fill_posture_rows_print_the_corpus_declared_stdout_on_c() {
    for case in [
        "statement-form-mutates-the-receiver",
        "bound-form-returned-keeps-the-source",
    ] {
        let (source, oracle) = row_source_and_oracle("tensor-fill-posture", case);
        assert_eq!(
            run_c_code(&program(&format!("tensor-fill-posture/{case}"), &source)),
            oracle,
            "tensor-fill-posture/{case} must print its declared stdout"
        );
    }
}

/// Every accepted row of `borrow-alias-call` outside the eight semantic
/// method-call rejections.
const BORROW_ALIAS_CALL_ACCEPTED: [&str; 23] = [
    "alias-of-another-tensor-does-not-overlap-this-one-1",
    "alias-of-another-tensor-does-not-overlap-this-one-2",
    "aliased-read-arguments-stay-legal-1",
    "aliased-read-arguments-stay-legal-2",
    "call-result-alias-is-replaced-by-a-rebind",
    "call-result-of-a-copied-argument-does-not-alias",
    "call-result-of-a-copied-bind-does-not-alias",
    "call-result-of-an-unrelated-tensor-does-not-overlap-1",
    "call-result-of-an-unrelated-tensor-does-not-overlap-2",
    "container-element-names-the-old-storage-after-a-source-rebind",
    "container-element-of-an-unrelated-tensor-does-not-overlap",
    "container-element-read-read-stays-legal",
    "container-rebind-replaces-the-element-aliases",
    "copy-bind-does-not-alias-1",
    "copy-bind-does-not-alias-2",
    "copy-bind-does-not-alias-3",
    "sequential-calls-release-call-scoped-borrows",
    "source-rebind-detaches-the-stale-alias",
    "unconditional-alias-rebind-clears-the-alias",
    "unrelated-tensor-is-not-an-overlap-1",
    "unrelated-tensor-is-not-an-overlap-2",
    "unrelated-tensor-is-not-an-overlap-3",
    "unrelated-tensor-is-not-an-overlap-4",
];

/// Every accepted row of `borrow-nonmut-tensor-write` outside the kernel-write
/// row, which keeps its grid-plan refusal below.
const BORROW_NONMUT_TENSOR_WRITE_ACCEPTED: [&str; 10] = [
    "bound-fill-of-a-nonmut-tensor-param-is-accepted",
    "copy-into-a-mut-tensor-param-is-accepted",
    "element-set-method-on-a-mut-tensor-param-is-accepted",
    "fill-statement-on-a-mut-tensor-param-is-accepted",
    "index-store-through-a-mut-tensor-param-is-accepted",
    "index-store-through-an-alias-of-a-mut-tensor-param-is-accepted",
    "mut-alias-of-a-mut-tensor-param-is-accepted",
    "passing-a-mut-tensor-param-to-a-mut-param-is-accepted",
    "reading-a-nonmut-tensor-param-is-accepted",
    "reading-through-an-alias-of-a-nonmut-tensor-param-is-accepted",
];

/// Every row of `own-param-writable` is accepted.
const OWN_PARAM_WRITABLE_ACCEPTED: [&str; 3] = [
    "mut-tensor-parameter-may-be-rebound-whole-on-the-host",
    "own-parameter-mutated-then-forwarded-to-mut-is-accepted",
    "own-tensor-parameter-may-be-rebound-whole",
];

#[test]
fn accepted_tensor_borrow_rows_build_and_run_as_c_programs() {
    for (directory, cases) in [
        ("borrow-alias-call", &BORROW_ALIAS_CALL_ACCEPTED[..]),
        (
            "borrow-nonmut-tensor-write",
            &BORROW_NONMUT_TENSOR_WRITE_ACCEPTED[..],
        ),
        ("own-param-writable", &OWN_PARAM_WRITABLE_ACCEPTED[..]),
    ] {
        for case in cases {
            let name = format!("{directory}/{case}");
            let code = program(&name, &row_source(directory, case));
            let run = run_c_output(&code);
            assert!(
                run.status.success(),
                "{name} must build and run: {}\n{}\n{code}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
}

/// The range-led lockstep reduction rows are bound to this target: their
/// joined heads have no MIR lowering, so the C walk is the one that folds
/// them, and each row must print its own declared stdout here.
#[test]
fn range_lockstep_reduction_rows_print_the_corpus_declared_stdout_on_c() {
    for case in ["range-lockstep-folds", "range-lockstep-implied"] {
        let (source, oracle) = row_source_and_oracle("reduction", case);
        assert_eq!(
            run_c_code(&program(&format!("reduction/{case}"), &source)),
            oracle,
            "reduction/{case} must print its declared stdout"
        );
    }
}

#[test]
fn the_kernel_write_row_keeps_the_grid_plan_refusal_on_c() {
    assert_eq!(
        rejected_construct(
            "borrow-nonmut-tensor-write/kernel-write-through-a-mut-tensor-param-is-accepted",
            &row_source(
                "borrow-nonmut-tensor-write",
                "kernel-write-through-a-mut-tensor-param-is-accepted",
            ),
        ),
        "kernel without a verified C grid-reduction execution plan"
    );
}
