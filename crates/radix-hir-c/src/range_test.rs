//! Range loops and the output kinds that share a statement position.

use crate::test_support::{emitted, run_c};

#[test]
fn an_inclusive_walk_to_the_cap_uses_the_checked_native_counter() {
    // The checked update holds at the endpoint instead of overflowing after it.
    let code = emitted("main {\n    for range 0…9223372036854775807 let i {\n    }\n}");
    assert!(code.contains("for (int64_t faber_r0"), "{code}");
    assert!(
        code.contains("faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)1, faber_u0, 1, &faber_done0)"),
        "{code}"
    );
}

/// An implied zero start never descends: negative ends hold no members and a
/// zero inclusive end runs once, while an explicit two-bound walk keeps the
/// bounds' direction (`0 ‥ -3` still descends).
#[test]
fn implied_ranges_ascend_but_explicit_ranges_keep_their_direction() {
    let code = emitted(
        "fn walk(int n) {\n    for exclusive n let i { print i }\n    for inclusive n let j { print j }\n    for range 0 ‥ -3 let k { print k }\n}\nmain { walk(-3) }",
    );
    assert_eq!(code.matches(" = true;").count(), 2, "{code}");
    assert!(code.contains("!faber_done0 && (faber_u0 ? faber_r0 < (int64_t)faber_e0 : faber_r0 > (int64_t)faber_e0)"), "{code}");
    assert!(code.contains("!faber_done1 && (faber_u1 ? faber_r1 <= (int64_t)faber_e1 : faber_r1 >= (int64_t)faber_e1)"), "{code}");
    // The explicit two-bound walk folds to a descending native loop.
    assert!(
        code.contains("faber_r2 > (int64_t)faber_e2; faber_r2 -= 1"),
        "{code}"
    );
}

/// Even an implied range that can hold no member still validates its written
/// stride: the positivity abort precedes the (empty) walk.
#[test]
fn empty_implied_range_still_checks_its_runtime_step() {
    let code = emitted(
        "main {\n    let int n ← -1\n    let int stride ← -2\n    for exclusive n step stride let i { print i }\n}",
    );
    let check = code
        .find("range step must be positive")
        .expect("step check");
    let walk = code.find("faber_r0 =").expect("counted range loop");
    assert!(check < walk, "{code}");
    assert!(code.contains("const bool faber_u0 = true;"), "{code}");
}

#[test]
fn empty_implied_range_evaluates_bounds_and_step_once_at_entry() {
    let source = "fn ending() → int {\n    print \"end\"\n    return -1\n}\nfn stride() → int {\n    print \"step\"\n    return 1\n}\nmain {\n    for exclusive ending() step stride() let i { print i }\n    print reduce via sum exclusive ending() let j { return j }\n}";
    assert_eq!(run_c(source), "end\nstep\nend\n0\n");
}

/// Zero and negative implied bounds execute as their member sets: empty for
/// negative ends, once for an inclusive zero end, and the explicit two-bound
/// reduction still sums its descending member sequence.
#[test]
fn implied_zero_bounds_execute_as_ascending_member_sets() {
    let source = "main {\n    let int bound ← -3\n    let int zero ← 0\n    for exclusive bound, inclusive zero let a, b { print a, b }\n    for exclusive bound let i { print i }\n    for inclusive bound let j { print j }\n    for exclusive zero let k { print k }\n    for inclusive zero let m { print m }\n    for range 0 ‥ -3 let p { print p }\n    print reduce via sum exclusive bound let q { return q * q }\n    print reduce via sum inclusive zero let r { return r + 1 }\n    print reduce via sum from 0 ‥ -3 let s { return s }\n}";
    assert_eq!(
        run_c(source),
        "0\n0\n-1\n-2\n0\n1\n-3\n",
        "negative implied bounds are empty, inclusive zero runs once, explicit walks descend"
    );
}

// Analyze only to obtain typed HIR; invoke the leaf directly without installing
// any presentation sidecar. Entry effects also show product axes are held once.
#[test]
fn presentation_free_range_callers() {
    use radix_codegen_shared::Codegen;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "fn ending() → int { print 10\n    return -1 }\nfn stride() → int { print 20\n    return 1 }\nmain {\n    for exclusive ending() step stride() let i { print i }\n    for range 0 ‥ ending(), range 0 … stride() let a, b { print a, b }\n    print reduce via sum exclusive ending() let j { return j }\n    print reduce via sum inclusive ending() let k { return k }\n    for range 0 ‥ -3 let p { print p }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "ranges.fab", &source, AnalyzeRequest::default())
        .expect("analyze ranges");
    // Lowered comma clauses are nested loops. Construct the semantic product
    // node explicitly, preserving the analyzed bounds and binder identities.
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    let S::Expr(outer) = &mut analyzed.hir.entry.as_mut().unwrap().statements[1].kind else {
        panic!("outer loop")
    };
    let E::Itera {
        binding,
        binding_name,
        iter,
        body,
        ..
    } = &outer.kind
    else {
        panic!("outer range")
    };
    let S::Expr(inner) = &body.statements[0].kind else {
        panic!("inner loop")
    };
    let E::Itera {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner range")
    };
    let mut ranges = vec![(**iter).clone(), (**inner_iter).clone()];
    for range in &mut ranges {
        let E::Intervallum { implied_start, .. } = &mut range.kind else {
            panic!("range")
        };
        *implied_start = true;
    }
    outer.kind = E::IteraRange {
        ranges,
        bindings: vec![(*binding, *binding_name), (*b, *n)],
        body: inner_body.clone(),
        mutable: false,
    };
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit presentation-free HIR")
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "10\n20\n10\n20\n10\n0\n10\n0\n0\n-1\n-2\n"
    );
}

#[test]
fn implied_stepped_reduction_hir_traps_on_empty_walk() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "fn bound() → int { return -1 }\nfn stride() → int { return -2 }\nmain {\n for exclusive bound() step stride() let i { print i }\n print reduce via sum inclusive bound() let k { return k }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "step.fab", &source, AnalyzeRequest::default())
        .expect("analyze ranges");
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let S::Expr(loop_expr) = &statements[0].kind else {
        panic!("loop")
    };
    let E::Itera { iter, .. } = &loop_expr.kind else {
        panic!("walk")
    };
    let E::Intervallum { step, .. } = &iter.kind else {
        panic!("range")
    };
    let step = step.clone();
    let S::Expr(print) = &mut statements[1].kind else {
        panic!("print")
    };
    let E::Scribe(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction { source, .. } = &mut args[0].kind else {
        panic!("reduction")
    };
    let E::Intervallum { step: target, .. } = &mut source.kind else {
        panic!("source")
    };
    *target = step;
    statements.remove(0);
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit stepped reduction")
        .code;
    let run = crate::test_support::run_c_output(&code);
    assert!(!run.status.success(), "invalid reduction step must trap");
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

#[test]
fn empty_implied_ranges_trap_on_nonpositive_steps() {
    for (bound, step) in [(0, 0), (-1, -2)] {
        let source = format!(
            "main {{\n    let int n ← {bound}\n    let int stride ← {step}\n    for exclusive n step stride let i {{ print i }}\n}}"
        );
        let stderr = crate::test_support::run_c_failure(&source);
        assert!(stderr.contains("range step must be positive"), "{stderr}");
    }
}

/// Bounds and strides are held once even when an implied range is empty.
#[test]
fn implied_empty_range_evaluates_bound_and_step_once() {
    let source = "fn bound() → int { print 11\n return -1 }\nfn stride() → int { print 22\n return 2 }\nmain {\n    for inclusive bound() step stride() let i { print i }\n    for range 3 … 0 step 2 let j { print j }\n}";
    assert_eq!(run_c(source), "11\n22\n3\n1\n");
}

#[test]
fn presentation_free_first_empty_range_evaluates_and_checks_step() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirReductionOp, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    for (head, bound, stride, succeeds) in [
        ("inclusive", -1, 2, true),
        ("inclusive", -1, 0, false),
        ("inclusive", -1, -2, false),
        ("exclusive", 0, 2, true),
        ("exclusive", 0, -2, false),
    ] {
        let source = crate::test_support::inline(&format!(
            "fn bound() → int {{ print 11\n return {bound} }}\nfn stride() → int {{ print 22\n return {stride} }}\nmain {{\n for exclusive bound() step stride() let i {{ print i }}\n print reduce via max inclusive -1\n print reduce via count {head} bound() let k {{ return true }}\n}}"
        ));
        let session = Session::new(Config::default().with_dev_locale_root());
        let mut analyzed = analyze_source(
            &session,
            "first_step.fab",
            &source,
            AnalyzeRequest::default(),
        )
        .unwrap();
        let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
        let S::Expr(loop_expr) = &statements[0].kind else {
            panic!("loop")
        };
        let E::Itera { iter, .. } = &loop_expr.kind else {
            panic!("walk")
        };
        let E::Intervallum { step, .. } = &iter.kind else {
            panic!("range")
        };
        let step = step.clone();
        let S::Expr(print) = &statements[1].kind else {
            panic!("print")
        };
        let E::Scribe(_, args) = &print.kind else {
            panic!("scribe")
        };
        let optional = args[0].ty;
        let S::Expr(print) = &mut statements[2].kind else {
            panic!("print")
        };
        let E::Scribe(_, args) = &mut print.kind else {
            panic!("scribe")
        };
        args[0].ty = optional;
        let E::Reduction { op, source, .. } = &mut args[0].kind else {
            panic!("reduction")
        };
        *op = HirReductionOp::First;
        let E::Intervallum { step: target, .. } = &mut source.kind else {
            panic!("source")
        };
        *target = step;
        statements.drain(..2);
        let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
            .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
            .unwrap()
            .code;
        let run = crate::test_support::run_c_output(&code);
        assert_eq!(run.status.success(), succeeds);
        if succeeds {
            assert_eq!(String::from_utf8_lossy(&run.stdout), "11\n22\nnihil\n");
        } else {
            assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
        }
    }
}

// Surface analysis currently refuses range lockstep. Build the same typed HIR
// from an accepted nested walk without relaxing that frontend refusal.
fn lockstep_from_nested(source: &str) -> String {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    let source = crate::test_support::inline(source);
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed =
        analyze_source(&session, "lockstep.fab", &source, AnalyzeRequest::default()).unwrap();
    let statement = analyzed
        .hir
        .entry
        .as_mut()
        .unwrap()
        .statements
        .iter_mut()
        .find(|statement| matches!(statement.kind, S::Expr(_)))
        .unwrap();
    let S::Expr(outer) = &mut statement.kind else {
        panic!("outer statement")
    };
    let E::Itera {
        binding,
        binding_name,
        iter,
        body,
        ..
    } = &outer.kind
    else {
        panic!("outer loop")
    };
    let S::Expr(inner) = &body.statements[0].kind else {
        panic!("inner statement")
    };
    let E::Itera {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner loop")
    };
    outer.kind = E::IteraLockstep {
        sources: vec![(**iter).clone(), (**inner_iter).clone()],
        bindings: vec![(*binding, *binding_name), (*b, *n)],
        coordinates: vec![],
        body: inner_body.clone(),
        mutable: false,
    };
    crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code
}

#[test]
fn lockstep_implied_ranges_hold_sources_and_walk_in_order() {
    let source = "fn bound() → int { print 10\n return 3 }\nfn stride() → int { print 20\n return 1 }\nfn other() → int { print 30\n return 2 }\nmain {\n for exclusive bound() step stride(), inclusive other() let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(source)),
        "10\n20\n30\n0 0\n1 1\n2 2\n"
    );
}

#[test]
fn lockstep_implied_empty_and_invalid_step() {
    let source = "fn bound() → int { return -1 }\nmain {\n for exclusive bound(), inclusive bound() let i, j { print i, j }\n print 7\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(source)),
        "7\n"
    );
    let invalid = "fn bound() → int { return -1 }\nfn stride() → int { return 0 }\nmain {\n for exclusive bound() step stride(), inclusive bound() let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&lockstep_from_nested(invalid));
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

#[test]
fn lockstep_implied_mismatch_traps_before_body() {
    let source = "fn bound() → int { return -1 }\nmain {\n for exclusive bound(), inclusive 0 let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&lockstep_from_nested(source));
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr)
            .contains("itera lockstep sources must have equal length")
    );
}

#[test]
fn lockstep_descending_range_and_list() {
    let source = "main {\n for range 3 … 0 step 2, from [10, 20] let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(source)),
        "3 10\n1 20\n"
    );
    let reversed = "main {\n for from [10, 20], range 3 … 0 step 2 let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(reversed)),
        "10 3\n20 1\n"
    );
}

#[test]
fn lockstep_checks_later_step_before_length_mismatch() {
    let source = "fn bad() → int { print 42\n return -1 }\nmain {\n for exclusive 0, range 0 … 3 step bad() let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&lockstep_from_nested(source));
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

#[test]
fn lockstep_inclusive_limit_does_not_overflow() {
    let source = "main {\n for range 9223372036854775806 … 9223372036854775807, inclusive 1 let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(source)),
        "9223372036854775806 0\n9223372036854775807 1\n"
    );
}

#[test]
fn lockstep_lists_still_walk_and_keep_coordinate() {
    let source = "main {\n for from [10, 20] and [30, 40] at [p] let i and j { print p, i, j }\n}";
    assert_eq!(run_c(source), "0 10 30\n1 20 40\n");
}

#[test]
fn lockstep_inclusive_zero_and_empty_exclusive_zero() {
    let singleton = "main {\n for inclusive 0, inclusive 0 let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(singleton)),
        "0 0\n"
    );
    let empty = "main {\n for exclusive 0, exclusive 0 let i, j { print i, j }\n print 7\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(empty)),
        "7\n"
    );
}

#[test]
fn lockstep_compares_lengths_beyond_signed_integer_limit() {
    let source = "main {\n for range -9223372036854775808 … 9223372036854775807, exclusive 0 let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&lockstep_from_nested(source));
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr)
            .contains("itera lockstep sources must have equal length")
    );
}

#[test]
fn lockstep_stored_range_retains_direction_and_endpoint() {
    let source =
        "main {\n let range<int> r ← 3 … 1\n for range r, inclusive 2 let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(source)),
        "3 0\n2 1\n1 2\n"
    );
}

#[test]
fn lockstep_range_continue_and_break_target_the_walk() {
    let source = "main {\n for exclusive 4, range 4 ‥ 0 let i, j {\n if i ≡ 1 { continue }\n if i ≡ 3 { break }\n print i, j\n }\n print 9\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(source)),
        "0 4\n2 2\n9\n"
    );
}

#[test]
fn nested_implied_range_entries_follow_outer_iterations() {
    let source = "fn outer() → int { print 10\n return 2 }\nfn inner(int i) → int { print i\n return i }\nmain {\n for exclusive outer(), inclusive inner(i) let i, j { print j }\n}";
    assert_eq!(run_c(source), "10\n0\n0\n1\n0\n1\n");
}

// Products are constructed directly because surface comma clauses lower to nested loops.
fn product_from_nested(source: &str) -> String {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(source);
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed =
        analyze_source(&session, "product.fab", &source, AnalyzeRequest::default()).unwrap();
    let S::Expr(outer) = &mut analyzed.hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!("outer statement")
    };
    let E::Itera {
        binding,
        binding_name,
        iter,
        body,
        ..
    } = &outer.kind
    else {
        panic!("outer loop")
    };
    let S::Expr(inner) = &body.statements[0].kind else {
        panic!("inner statement")
    };
    let E::Itera {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner loop")
    };
    outer.kind = E::IteraRange {
        ranges: vec![(**iter).clone(), (**inner_iter).clone()],
        bindings: vec![(*binding, *binding_name), (*b, *n)],
        body: inner_body.clone(),
        mutable: false,
    };
    crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code
}

#[test]
fn implied_product_prepares_empty_axes_and_checks_later_stride() {
    let source = "fn first() → int { print 10\n return -1 }\nfn second() → int { print 20\n return 2 }\nfn stride() → int { print 30\n return 1 }\nmain {\n for exclusive first(), inclusive second() step stride() let i, j { print i, j }\n print 40\n}";
    assert_eq!(
        crate::test_support::run_c_code(&product_from_nested(source)),
        "10\n20\n30\n40\n"
    );
    let invalid = "fn stride() → int { return 0 }\nmain {\n for exclusive -1, inclusive 2 step stride() let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&product_from_nested(invalid));
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

#[test]
fn lockstep_mixed_sources_evaluate_once_in_order() {
    let source = "fn values() → list<int> { print 10\n return [7, 8] }\nfn bound() → int { print 20\n return 2 }\nfn stride() → int { print 30\n return 1 }\nmain {\n for from values(), exclusive bound() step stride() let x, i { print x, i }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_from_nested(source)),
        "10\n20\n30\n7 0\n8 1\n"
    );
}

#[test]
fn nested_empty_implied_range_does_not_enter_inner_source() {
    let source = "fn inner() → int { print 10\n return 2 }\nfn invalid() → int { return 0 }\nmain {\n for inclusive -1, exclusive inner() step invalid() let i, j { print i, j }\n print 20\n}";
    assert_eq!(run_c(source), "20\n");
}
