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

use crate::test_support::{
    build_c_object, inline, program, rejected_construct, rejected_shaped_lift, run_c_code,
    run_c_output,
};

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
    for case in [
        "range-lockstep-folds-c",
        "range-lockstep-implied-c",
        "range-lockstep-conversion-c",
    ] {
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

/// One corpus row's Faber body re-wrapped with the row's own declared locale,
/// plus its declared `+++ text stdout` oracle when the row declares one. The
/// tensor-lift rows are written in the `la` locale, so the English wrapper the
/// other helpers use would not parse them.
fn row_body_locale_oracle(directory: &str, case: &str) -> (String, String, Option<String>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../corpus/behavior/{directory}/{case}/main.fab"));
    let source = std::fs::read_to_string(&path).expect("the corpus row is in the repository");
    let locale = source
        .split_once("locale = \"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map_or("en", |(locale, _)| locale)
        .to_owned();
    let (_, body_and_oracle) = source
        .split_once("+++ faber\n")
        .expect("the corpus row has a Faber source section");
    let (body, oracle) = match body_and_oracle.split_once("\n+++ text stdout\n") {
        Some((body, oracle)) => (body, Some(oracle.to_owned())),
        None => (body_and_oracle, None),
    };
    (
        format!("+++ toml\nlocale = \"{locale}\"\n+++ faber\n{body}\n"),
        locale,
        oracle,
    )
}

/// The three run rows of the tensor select and nullable fill work print their
/// declared stdout through the full C route: scalar branches beside tensor
/// branches, both select sides evaluated, and `vel singula` filling none cells.
#[test]
fn tensor_select_and_nullable_fill_run_rows_print_the_corpus_declared_stdout_on_c() {
    for case in [
        "select-takes-scalar-branches",
        "logic-and-select-evaluate-both-sides",
        "coalesce-fills-the-none-elements",
    ] {
        let (source, locale, oracle) = row_body_locale_oracle("tensor-lift", case);
        let Some(oracle) = oracle else {
            panic!("tensor-lift/{case} declares its stdout (locale {locale})")
        };
        assert_eq!(
            run_c_code(&program(&format!("tensor-lift/{case}"), &source)),
            oracle,
            "tensor-lift/{case} must print its declared stdout"
        );
    }
}

/// The three `check_only` rows are function-only (no entry point), so the C
/// route must accept and lower them, and the generated translation unit must
/// compile without an entry point. The emitted text pins the lowering each row
/// needs: the boolean-mask reads for both select rows, the u8 range-rule store
/// for the integer mask, and the `opt_i64` nullable carrier for the `vel` lift.
#[test]
fn tensor_select_and_nullable_fill_check_only_rows_lower_into_c() {
    for (case, needles) in [
        (
            "select-lifts-the-value-conditional-over-a-mask-1",
            &["faber_tensor_bool_flat_at"][..],
        ),
        (
            "select-lifts-the-value-conditional-over-a-mask-2",
            &["faber_tensor_bool_flat_at", "faber_fit_u8"][..],
        ),
        (
            "vel-lifts-over-nullable-elements",
            &["faber_tensor_opt_i64", "faber_tensor_i64_filled_shape"][..],
        ),
    ] {
        let (source, _, _) = row_body_locale_oracle("tensor-lift", case);
        let code = program(&format!("tensor-lift/{case}"), &source);
        for needle in needles {
            assert!(
                code.contains(needle),
                "tensor-lift/{case} must lower through {needle}"
            );
        }
        build_c_object(&code);
    }
}

/// A nullable-element tensor `accipe` read is a struct cell, so its absent
/// initializer must be a valid C compound literal: `faber_opt_i64 x = 0` is
/// rejected, and only compiling the emitted unit shows it.
#[test]
fn a_nullable_tensor_element_read_builds_and_runs_on_c() {
    let source = concat!(
        "+++ toml\n",
        "locale = \"la\"\n",
        "+++ faber\n",
        "functio primus(tensor<numerus ∪ nihil, [2]> a) → numerus {\n",
        "    redde a.accipe([0]) vel 0\n",
        "}\n",
        "incipit {\n",
        "    sit lista<numerus ∪ nihil> data ← [7, nulla]\n",
        "    sit tensor<numerus ∪ nihil, [2]> t ← data ↦ tensor<numerus ∪ nihil, [2]>\n",
        "    nota primus(t)\n",
        "}\n",
    );
    let code = program("tensor-lift/nullable-element-read", source);
    assert!(
        code.contains("faber_tensor_opt_i64_offset") && code.contains("(faber_opt_i64){0}"),
        "the nullable read must initialize an optional cell with a compound literal"
    );
    assert_eq!(run_c_code(&code), "7\n");
}

/// A boolean-result select (mask and branches all boolean) lifts like the
/// numeric rows: the mask reads through `faber_tensor_bool_flat_at` and each
/// cell takes the boolean branch value the mask selects.
#[test]
fn a_boolean_branch_select_runs_on_c() {
    let body = "main {\n    let list<f32> xs ← [1.0, 3.0]\n    let list<f32> ys ← [2.0, 2.0]\n    let tensor<f32, [2]> a ← xs ↦ tensor<f32, [2]>\n    let tensor<f32, [2]> b ← ys ↦ tensor<f32, [2]>\n    print a ≻ b ✓ a ≻ b ✗ a ≼ b\n}";
    let code = program("tensor-lift/bool-branch-select", &inline(body));
    assert_eq!(run_c_code(&code), "[true, true]\n");
}

/// A nullable-element tensor of a float payload keeps the shared refusal: the
/// C nullable carrier admits only `numerus ∪ nihil` cells.
#[test]
fn a_float_nullable_tensor_fill_keeps_the_shared_lift_refusal_on_c() {
    let source = inline(
        "fn fill(tensor<f64 ∪ none, [2]> a) → tensor<f64, [2]> {\n    return a coalesce each 0.0\n}",
    );
    rejected_shaped_lift(
        "tensor-lift/float-nullable-fill",
        &source,
        "tensor_lift_unsupported_on_target",
    );
}

#[test]
fn range_lockstep_conversion_stops_before_the_term_on_c() {
    let source = row_source("reduction", "range-lockstep-conversion-stop-c");
    let run = run_c_output(&program("range-lockstep-conversion-stop-c", &source));
    assert_eq!(run.status.code(), Some(65));
    assert_eq!(String::from_utf8_lossy(&run.stdout), "before\n");
    assert!(String::from_utf8_lossy(&run.stderr).contains("integer conversion out of range"));
}

/// An unproven dynamic length beside a converted binder is admitted on C:
/// the walk compares both lengths before the body and traps when they differ.
#[test]
fn range_lockstep_conversion_traps_unproven_mismatch_before_the_term_on_c() {
    let source = row_source("reduction", "range-lockstep-conversion-unproven-c");
    let run = run_c_output(&program("range-lockstep-conversion-unproven-c", &source));
    assert_eq!(run.status.code(), Some(70));
    assert_eq!(String::from_utf8_lossy(&run.stdout), "before\n");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length"),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn tensor_method_extrema_rows_print_the_corpus_oracle_on_c() {
    for case in [
        "tensor-method-extrema-exact-and-nullable",
        "tensor-method-extrema-unsigned-exact",
    ] {
        let (source, oracle) = row_source_and_oracle("reduction", case);
        assert_eq!(run_c_code(&program(case, &source)), oracle, "{case}");
    }
}
