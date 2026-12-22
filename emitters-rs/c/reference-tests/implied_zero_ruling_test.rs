//! The implied-zero range ruling on C, driven through the real pipeline.
//!
//! `exclusive n` / `inclusive n` ascend from zero and hold no member on a
//! negative end, an inclusive zero end runs once, empty reductions settle on
//! their identities, a written step is validated once at entry even for an
//! empty walk, and explicit two-bound ranges keep their direction. Every case
//! here reports through `assert` so it runs without a console contract.

use crate::test_support::{
    compile_c, emitted, inline, program, run_c_failure, run_c_failure_status, run_c_output,
};

fn runs_cleanly(body: &str) {
    let run = run_c_output(&program("implied-zero-ruling.fab", &inline(body)));
    assert!(
        run.status.success(),
        "generated C program failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn implied_zero_loops_ascend_from_zero_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   mut list<int> seen ← []\n\
         \x20   let int negative ← -3\n\
         \x20   let int zero ← 0\n\
         \x20   for exclusive negative let i { seen.append(i) }\n\
         \x20   for inclusive negative let i { seen.append(i) }\n\
         \x20   for exclusive -3 let i { seen.append(i) }\n\
         \x20   for inclusive -3 step 2 let i { seen.append(i) }\n\
         \x20   for exclusive zero let i { seen.append(i) }\n\
         \x20   for exclusive zero step 2 let i { seen.append(i) }\n\
         \x20   assert seen.length() ≡ 0\n\
         \x20   for inclusive zero let i { seen.append(i) }\n\
         \x20   for inclusive zero step 2 let i { seen.append(i) }\n\
         \x20   assert seen.length() ≡ 2\n\
         \x20   for inclusive 3 let i { seen.append(i) }\n\
         \x20   for exclusive 3 step 2 let i { seen.append(i) }\n\
         \x20   assert seen.length() ≡ 8\n\
         \x20   assert seen[2] ≡ 0\n\
         \x20   assert seen[3] ≡ 1\n\
         \x20   assert seen[4] ≡ 2\n\
         \x20   assert seen[5] ≡ 3\n\
         \x20   assert seen[6] ≡ 0\n\
         \x20   assert seen[7] ≡ 2\n\
         }",
    );
}

#[test]
fn implied_zero_nested_and_lockstep_clauses_ascend_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   mut list<int> seen ← []\n\
         \x20   let int negative ← -1\n\
         \x20   for exclusive negative, inclusive 2 let i, j { seen.append(i * 10 + j) }\n\
         \x20   for exclusive 2, inclusive negative let i, j { seen.append(i * 10 + j) }\n\
         \x20   for exclusive -2 with inclusive -1 let i with j { seen.append(i + j) }\n\
         \x20   for exclusive negative with exclusive 0 let i with j { seen.append(i + j) }\n\
         \x20   assert seen.length() ≡ 0\n\
         \x20   for inclusive 0 with inclusive 0 step 1 let i with j { seen.append(i + j) }\n\
         \x20   assert seen.length() ≡ 1\n\
         \x20   assert seen[0] ≡ 0\n\
         \x20   for inclusive negative, inclusive 1 let i, j { seen.append(i * 10 + j) }\n\
         \x20   assert seen.length() ≡ 1\n\
         }",
    );
}

#[test]
fn implied_zero_reductions_settle_on_their_identities_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   let int negative ← -2\n\
         \x20   let int zero ← 0\n\
         \x20   assert (reduce via sum exclusive negative) ≡ 0\n\
         \x20   assert (reduce via sum inclusive negative) ≡ 0\n\
         \x20   assert (reduce via sum exclusive -3) ≡ 0\n\
         \x20   assert (reduce via sum inclusive 0) ≡ 0\n\
         \x20   assert (reduce via sum inclusive 0 let k { return k + 1 }) ≡ 1
\
         \x20   assert (reduce via sum inclusive negative let k { return k + 1 }) ≡ 0\n\
         \x20   assert (reduce via product exclusive zero) ≡ 1\n\
         \x20   assert (reduce via product inclusive negative) ≡ 1\n\
         \x20   assert (reduce via product inclusive 0) ≡ 0\n\
         \x20   assert (reduce via product inclusive 3) ≡ 0\n\
         \x20   assert (reduce via count exclusive -3) ≡ 0\n\
         \x20   assert (reduce via count inclusive negative let k { return 1 / k ≻ 0 }) ≡ 0\n\
         \x20   assert (reduce via count inclusive zero let k { return k ≡ 0 }) ≡ 1\n\
         \x20   assert (reduce via all exclusive negative let k { return 1 / k ≻ 0 })\n\
         \x20   assert (reduce via any inclusive negative let k { return true }) ≡ false\n\
         \x20   assert (reduce via all inclusive 3 let k { return k ≺ 4 })\n\
         \x20   assert (reduce via any exclusive 3 let k { return k ≡ 2 })\n\
         }",
    );
}

#[test]
fn empty_implied_walks_evaluate_bound_and_step_once_then_validate_the_step() {
    let code = emitted(
        "fn bound() → int { return -3 }\nfn stride() → int { return -2 }\nmain {\n    for exclusive bound() step stride() let i { let int x ← i }\n    for inclusive bound() step 2 let j { let int y ← j }\n}",
    );
    // Each effectful entry is held exactly once, before any loop opens.
    assert_eq!(code.matches("bound()").count(), 2, "{code}");
    assert_eq!(code.matches("stride()").count(), 1, "{code}");
    let stride_call = code.find("stride()").expect("stride call");
    let check = code
        .find("range step must be positive")
        .expect("step check");
    let walk = code.find("for (int64_t faber_r0").expect("first walk");
    assert!(stride_call < check && check < walk, "{code}");
    // The implied walk never selects a runtime direction: it is fixed ascending.
    assert_eq!(code.matches("= true;").count(), 2, "{code}");

    let stderr = run_c_failure(
        "fn stride() → int { return -2 }\nmain {\n    for exclusive 0 step stride() let i { let int x ← i }\n}",
    );
    assert!(stderr.contains("range step must be positive"), "{stderr}");
    let stderr = run_c_failure(
        "main {\n    let int stride ← 0\n    for inclusive -1 step stride let i { let int x ← i }\n}",
    );
    assert!(stderr.contains("range step must be positive"), "{stderr}");
}

#[test]
fn explicit_two_bound_walks_keep_their_direction_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   mut list<int> seen ← []\n\
         \x20   for range 0 ‥ -3 let i { seen.append(i) }\n\
         \x20   assert seen.length() ≡ 3\n\
         \x20   assert seen[0] ≡ 0\n\
         \x20   assert seen[1] ≡ -1\n\
         \x20   assert seen[2] ≡ -2\n\
         \x20   for range 10 … 0 step 5 let i { seen.append(i) }\n\
         \x20   assert seen.length() ≡ 6\n\
         \x20   assert seen[3] ≡ 10\n\
         \x20   assert seen[4] ≡ 5\n\
         \x20   assert seen[5] ≡ 0\n\
         \x20   for range 0 ‥ -3 with 10 … 0 step 5 let i with j { seen.append(i + j) }\n\
         \x20   assert seen.length() ≡ 9\n\
         \x20   assert seen[6] ≡ 10\n\
         \x20   assert seen[7] ≡ 4\n\
         \x20   assert seen[8] ≡ -2\n\
         \x20   assert (reduce via sum from 0 ‥ -3) ≡ -3\n\
         \x20   assert (reduce via count from 10 … 0 step 5 let k { return true }) ≡ 3\n\
         }",
    );
}

/// Nested clauses walk each later axis inside every outer member: a negative
/// implied later bound holds nothing, an inclusive zero later bound holds one
/// member per outer member, and a written two-bound later axis keeps its
/// direction.
#[test]
fn nested_implied_clauses_walk_ascending_member_sets_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   mut list<int> seen ← []\n\
         \x20   let int negative ← -3\n\
         \x20   let int zero ← 0\n\
         \x20   for exclusive negative, inclusive 3 let i, j { seen.append(i * 10 + j) }\n\
         \x20   for exclusive 2, inclusive negative step 2 let i, j { seen.append(i * 10 + j) }\n\
         \x20   for exclusive 2, exclusive negative let i, j { seen.append(i * 10 + j) }\n\
         \x20   assert seen.length() ≡ 0\n\
         \x20   for exclusive 2, inclusive zero let i, j { seen.append(i * 10 + j) }\n\
         \x20   for inclusive zero, inclusive zero let i, j { seen.append(i * 10 + j) }\n\
         \x20   assert seen.length() ≡ 3\n\
         \x20   assert seen[0] ≡ 0\n\
         \x20   assert seen[1] ≡ 10\n\
         \x20   assert seen[2] ≡ 0\n\
         \x20   for exclusive 2, inclusive 3 step 2 let i, j { seen.append(i * 10 + j) }\n\
         \x20   assert seen.length() ≡ 7\n\
         \x20   assert seen[3] ≡ 0\n\
         \x20   assert seen[4] ≡ 2\n\
         \x20   assert seen[5] ≡ 10\n\
         \x20   assert seen[6] ≡ 12\n\
         \x20   for range 10 … 8, inclusive 0 let i, j { seen.append(i) }\n\
         \x20   for exclusive 2, range 10 … 0 step 5 let i, j { seen.append(i * 100 + j) }\n\
         \x20   assert seen.length() ≡ 16\n\
         \x20   assert seen[7] ≡ 10\n\
         \x20   assert seen[9] ≡ 8\n\
         \x20   assert seen[10] ≡ 10\n\
         \x20   assert seen[12] ≡ 0\n\
         \x20   assert seen[13] ≡ 110\n\
         \x20   assert seen[15] ≡ 100\n\
         }",
    );
}

/// Once the outer axis is entered, a later implied axis validates its written
/// step even when its negative bound holds no member: the range-head
/// `invalid-product-step` receipt, which must trap rather than run clean.
#[test]
fn entered_outer_axis_still_validates_a_later_implied_step() {
    for later in ["inclusive bound() step stride()", "inclusive -3 step -2"] {
        let source = format!(
            "fn bound() → int {{ return -3 }}\nfn stride() → int {{ return -2 }}\nmain {{\n    for exclusive 2, {later} let i, j {{ let int x ← i + j }}\n}}"
        );
        let (code, stderr) = run_c_failure_status(&source);
        assert_eq!(code, 70, "{later}: {stderr}");
        assert!(
            stderr.contains("range step must be positive"),
            "{later}: {stderr}"
        );
    }
}

/// An empty outer implied clause never enters its later clause: the later
/// bound and step are not evaluated and an invalid later stride is not
/// reached, so the walk is a clean no-op (the range-head
/// `empty-outer-skips-inner-step` receipt). Each later source divides by zero
/// when reached. The same later bound under an entered outer axis is reached
/// and traps, which shows the sources are not inert.
#[test]
fn empty_outer_implied_clause_skips_the_later_bound_and_step_on_c() {
    let sources =
        "fn bound(int n) → int { return 1 / n }\nfn stride(int n) → int { return 1 / n }\n";
    for head in [
        "exclusive 0, inclusive bound(0) step stride(0)",
        "exclusive -3, inclusive bound(0) step stride(0)",
        "inclusive -1, exclusive bound(0) step stride(0)",
    ] {
        let body = format!("{sources}main {{ for {head} let i, j {{ let int x ← i + j }} }}");
        runs_cleanly(&body);
    }
    run_c_failure(
        "fn bound(int n) → int { return 1 / n }\nmain {\n    for exclusive 2, inclusive bound(0) let i, j { let int x ← i + j }\n}",
    );
}

/// A written step is validated at the entry of an empty implied axis in
/// lockstep and reduction clauses as well, before anything is walked.
#[test]
fn empty_implied_lockstep_and_reduction_axes_validate_written_steps() {
    for head in [
        "exclusive 0 step -2 with exclusive 0",
        "inclusive -1 with inclusive -1 step -2",
    ] {
        let source = format!("main {{ for {head} let i with j {{ let int x ← i + j }} }}");
        let (code, stderr) = run_c_failure_status(&source);
        assert_eq!(code, 70, "{head}: {stderr}");
        assert!(
            stderr.contains("range step must be positive"),
            "{head}: {stderr}"
        );
    }
    for reduction in [
        "sum inclusive -3 step -2 let i { return i }",
        "sum exclusive 0 step 0",
    ] {
        let source = format!("main {{ let int x ← (reduce via {reduction}) }}");
        let (code, stderr) = run_c_failure_status(&source);
        assert_eq!(code, 70, "{reduction}: {stderr}");
        assert!(
            stderr.contains("range step must be positive"),
            "{reduction}: {stderr}"
        );
    }
}

/// Extrema and first reductions over an empty implied member set settle on
/// `none`, a zero inclusive bound holds its single member, and an explicit
/// descending two-bound reduction keeps its member order.
#[test]
fn implied_zero_extrema_reductions_settle_on_none_on_c() {
    runs_cleanly(
        "main {\n\
         \x20   let int negative ← -3\n\
         \x20   assert (reduce via max inclusive negative) ⊨ none\n\
         \x20   assert (reduce via min exclusive negative) ⊨ none\n\
         \x20   assert (reduce via first inclusive negative let k { return true }) ⊨ none\n\
         \x20   assert (reduce via max inclusive -1 step 2 let k { return k }) ⊨ none\n\
         \x20   assert (reduce via max inclusive 0) ≡ 0\n\
         \x20   assert (reduce via min inclusive 0) ≡ 0\n\
         \x20   assert (reduce via first inclusive 0 let k { return k ≡ 0 }) ⊭ none\n\
         \x20   assert (reduce via max inclusive 3) ≡ 3\n\
         \x20   assert (reduce via min inclusive 3 let k { return k - 5 }) ≡ -5\n\
         \x20   assert (reduce via max from 3 … 1) ≡ 3\n\
         \x20   assert (reduce via min from 3 … 1) ≡ 1\n\
         \x20   assert (reduce via first from 3 … 0 step 2 let k { return true }) ⊭ none\n\
         }",
    );
}

/// A stored implied range keeps its ascending member set: the walk reads its
/// direction from the stored bounds, so a negative end holds nothing, an
/// inclusive zero end holds `0` once, and an explicit two-bound range stored
/// beside them keeps descending. The surface parser refuses implied heads in
/// value positions, so the HIR surgery mirrors the imported-HIR paths.
#[test]
fn stored_implied_ranges_walk_ascending_member_sets_on_c() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirRangeKind, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = inline(
        "main {\n\
         \x20   let int end ← -3\n\
         \x20   let range<int> neg ← 0 ‥ end\n\
         \x20   mut list<int> seen ← []\n\
         \x20   for range neg let i { seen.append(i) }\n\
         \x20   assert seen.length() ≡ 0\n\
         \x20   let range<int> closed ← 0 ‥ end\n\
         \x20   for range closed let j { seen.append(j) }\n\
         \x20   assert seen.length() ≡ 0\n\
         \x20   let range<int> zero ← 0 ‥ 0\n\
         \x20   for range zero let k { seen.append(k) }\n\
         \x20   assert seen.length() ≡ 1\n\
         \x20   assert seen[0] ≡ 0\n\
         \x20   let range<int> written ← 0 ‥ end\n\
         \x20   for range written let m { seen.append(m) }\n\
         \x20   assert seen.length() ≡ 4\n\
         \x20   assert seen[1] ≡ 0\n\
         \x20   assert seen[2] ≡ -1\n\
         \x20   assert seen[3] ≡ -2\n\
         }",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "stored.fab", &source, AnalyzeRequest::default())
        .expect("analyze stored ranges");
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let mut flip = |statement: &mut radix_hir::HirStatement, inclusive: bool| {
        let S::Local(local) = &mut statement.kind else {
            panic!("local binding")
        };
        let E::Range {
            implied_start,
            kind,
            ..
        } = &mut local.init.as_mut().unwrap().kind
        else {
            panic!("range initializer")
        };
        *implied_start = true;
        *kind = if inclusive {
            HirRangeKind::Inclusive
        } else {
            HirRangeKind::Exclusive
        };
    };
    flip(&mut statements[1], false);
    flip(&mut statements[5], true);
    flip(&mut statements[8], true);
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit stored implied ranges")
        .code;
    let run = run_c_output(&code);
    assert!(
        run.status.success(),
        "generated C program failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// A generator frame holds its implied bound as a frame field and still
/// ascends only: a negative bound yields nothing, an inclusive zero bound
/// yields its member once, a written step traps on an empty walk, and an
/// explicit descending head keeps its direction inside the frame.
#[test]
fn implied_zero_generator_frames_walk_ascending_member_sets_on_c() {
    runs_cleanly(
        "fn open(int end) generator → int {\n\
         \x20   for exclusive end let i { yield i + 1 }\n\
         }\n\
         fn closed(int end) generator → int {\n\
         \x20   for inclusive end let i { yield i + 1 }\n\
         }\n\
         fn stepped(int end) generator → int {\n\
         \x20   for exclusive end step 2 let i { yield i + 1 }\n\
         }\n\
         fn descending() generator → int {\n\
         \x20   for range 0 ‥ -3 let i { yield i + 10 }\n\
         }\n\
         main {\n\
         \x20   mut list<int> seen ← []\n\
         \x20   for from open(-3) let n { seen.append(n) }\n\
         \x20   for from open(0) let n { seen.append(n) }\n\
         \x20   for from closed(-1) let n { seen.append(n) }\n\
         \x20   for from stepped(-1) let n { seen.append(n) }\n\
         \x20   assert seen.length() ≡ 0\n\
         \x20   for from closed(0) let n { seen.append(n) }\n\
         \x20   for from stepped(5) let n { seen.append(n) }\n\
         \x20   assert seen.length() ≡ 4\n\
         \x20   assert seen[0] ≡ 1\n\
         \x20   assert seen[1] ≡ 1\n\
         \x20   assert seen[2] ≡ 3\n\
         \x20   assert seen[3] ≡ 5\n\
         \x20   for from descending() let n { seen.append(n) }\n\
         \x20   assert seen.length() ≡ 7\n\
         \x20   assert seen[4] ≡ 10\n\
         \x20   assert seen[5] ≡ 9\n\
         \x20   assert seen[6] ≡ 8\n\
         }",
    );
    for head in ["exclusive 0 step -2", "inclusive -1 step 0"] {
        let source = format!(
            "fn walked() generator → int {{ for {head} let i {{ yield i }} }}\nmain {{ for from walked() let n {{ let int x ← n }} }}"
        );
        let (code, stderr) = run_c_failure_status(&source);
        assert_eq!(code, 70, "{head}: {stderr}");
        assert!(
            stderr.contains("range step must be positive"),
            "{head}: {stderr}"
        );
    }
}

/// An implied head whose bound is wider than the fixed-width counter (a `u64`
/// bound at the top of its range) or arbitrary precision (`inf`, the Magnus
/// carrier) ascends only as well: a negative or zero bound holds no member,
/// an inclusive zero bound holds `0` once, a written step on an empty
/// arbitrary-precision head traps at entry, and the explicit `0 ‥ -3` head
/// beside them keeps descending on the arbitrary-precision carrier. A
/// reduction over a
/// Magnus range is refused on C before emission (`E1765`, `magnus range
/// reduction`), so its implied-zero form has no C path to walk.
#[test]
fn implied_zero_wide_and_arbitrary_precision_bounds_ascend_on_c() {
    runs_cleanly(
        "fn collect(u64 n) → u64 {\n\
         \x20   for inclusive n let i { return i }\n\
         \x20   return 99\n\
         }\n\
         fn wide(inf n) → int {\n\
         \x20   mut list<int> values ← []\n\
         \x20   for exclusive n step 2 let i { values.append(1) }\n\
         \x20   return values.length()\n\
         }\n\
         main {\n\
         \x20   let inf negative ← -3\n\
         \x20   let inf zero ← 0\n\
         \x20   let u64 uz ← 0\n\
         \x20   mut list<int> seen ← []\n\
         \x20   for exclusive negative let i { seen.append(1) }\n\
         \x20   for inclusive negative step 2 let i { seen.append(1) }\n\
         \x20   for exclusive zero let i { seen.append(1) }\n\
         \x20   for exclusive uz let i { seen.append(1) }\n\
         \x20   assert seen.length() ≡ 0\n\
         \x20   for inclusive zero let i { seen.append(1) }\n\
         \x20   for inclusive negative + 5 step 2 let i { seen.append(1) }\n\
         \x20   assert seen.length() ≡ 3\n\
         \x20   assert wide(negative) ≡ 0\n\
         \x20   assert wide(zero) ≡ 0\n\
         \x20   assert wide(5) ≡ 3\n\
         \x20   assert collect(0) ≡ 0\n\
         \x20   assert collect(18446744073709551615) ≡ 0\n\
         \x20   seen ← []\n\
         \x20   for range zero ‥ negative let i { seen.append(1) }\n\
         \x20   assert seen.length() ≡ 3\n\
         }",
    );
    let refused = compile_c(
        "implied-zero-magnus-reduction.fab",
        &inline(
            "main {\n    let inf negative ← -3\n    let int x ← (reduce via sum exclusive negative)\n}",
        ),
    );
    assert!(
        refused.output.is_none(),
        "a Magnus range reduction emits no C"
    );
    assert!(
        refused.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == Some("E1765")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "construct" && arg.value == "magnus range reduction")
        }),
        "{:?}",
        refused.diagnostics
    );
    for bound in ["negative", "zero"] {
        let source = format!(
            "main {{\n    let inf negative ← -3\n    let inf zero ← 0\n    let inf stride ← 0\n    for inclusive {bound} step stride let i {{ let int x ← 1 }}\n}}"
        );
        let (code, stderr) = run_c_failure_status(&source);
        assert_eq!(code, 70, "{bound}: {stderr}");
        assert!(
            stderr.contains("range step must be positive"),
            "{bound}: {stderr}"
        );
    }
}
