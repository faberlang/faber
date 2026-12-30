//! C emission and execution proofs for the supported scalar range-reduction slice.

use crate::test_support::{emitted, run_c_with_worker_count};
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

#[test]
fn float_grid_sum_and_product_use_the_fixed_block_fold() {
    let source = "@ public\nkernel total(tensor<f32, [4]> xs) → f32 {\n    return reduce via sum from xs at [i] thread lane let x { return x }\n}\n@ public\nkernel product(tensor<f32, [4]> xs) → f32 {\n    return reduce via product from xs at [i] thread lane let x { return x }\n}\nmain {\n    mut tensor<f32, [4]> xs ← tf32[4] {}\n    xs[[0]] ← 1.5\n    xs[[1]] ← 2.0\n    xs[[2]] ← 3.0\n    xs[[3]] ← 4.0\n    print total(xs)\n    print product(xs)\n}";
    let code = emitted(source);
    assert!(code.contains("faber_grid_reduce_f32"), "{code}");
    assert!(code.contains("faber_generated_worker_count"), "{code}");
    for workers in [1, 2, 4] {
        let worker_count = NonZeroU32::new(workers).expect("positive worker count");
        assert_eq!(
            run_c_with_worker_count(source, HostWorkerCount::Fixed(worker_count)),
            "10.5\n36.0\n",
            "C grid reductions with {workers} workers"
        );
    }
}

#[test]
fn float_grid_sum_keeps_the_canonical_block_order_at_every_worker_count() {
    let source = "@ public\nkernel total64(tensor<f64, [2048]> xs) → f64 {\n    return reduce via sum from xs at [i] thread lane let x { return x }\n}\n@ public\nkernel total32(tensor<f32, [2048]> xs) → f32 {\n    return reduce via sum from xs at [i] thread lane let x { return x }\n}\nmain {\n    mut tensor<f64, [2048]> wide ← tf64[2048] {}\n    mut tensor<f32, [2048]> narrow ← tf32[2048] {}\n    for range 0 ‥ 2048 let i {\n        wide[[i]] ← 1.0\n        narrow[[i]] ← 1.0\n    }\n    wide[[0]] ← 10000000000000000.0\n    wide[[2047]] ← -10000000000000000.0\n    narrow[[0]] ← 100000000.0\n    narrow[[2047]] ← -100000000.0\n    print total64(wide)\n    print total32(narrow)\n}";
    for workers in [1, 2, 4] {
        let worker_count = NonZeroU32::new(workers).expect("positive worker count");
        assert_eq!(
            run_c_with_worker_count(source, HostWorkerCount::Fixed(worker_count)),
            "1024.0\n1024.0\n",
            "canonical float sum with {workers} workers"
        );
    }
}

#[test]
fn float_grid_snapshots_a_mut_tensor_parameter_capture() {
    let source = r#"
@ public
kernel total(tensor<f32, [4]> xs, mut tensor<f32, [1]> bias) → f32 {
    return reduce via sum from xs at [i] thread lane let x {
        return x + bias[0]
    }
}
main {
    mut tensor<f32, [4]> xs ← tf32[4] {}
    mut tensor<f32, [1]> bias ← tf32[1] {}
    xs[[0]] ← 1.0
    xs[[1]] ← 2.0
    xs[[2]] ← 3.0
    xs[[3]] ← 4.0
    bias[[0]] ← 2.0
    print total(xs, mut bias)
}
"#;
    assert_eq!(
        run_c_with_worker_count(source, HostWorkerCount::Fixed(NonZeroU32::new(2).unwrap())),
        "18.0\n"
    );
}

#[test]
fn grid_capture_keeps_ref_scalar_parameters_refused() {
    assert_eq!(
        crate::test_support::rejected(
            "kernel total(tensor<f32, [1]> xs, ref f32 bias) → f32 { return reduce via sum from xs at [i] thread lane let x { return x + bias } }\nmain { }"
        ),
        "grid capture without a by-value read-only carrier"
    );
}

#[test]
fn float_grid_full_body_captures_and_rank_two_output_abi() {
    let source = r#"
@ public
kernel total(tensor<f32, [3, 11]> xs, tensor<f32, [3, 11]> ys, f32 scale,
             mut tensor<f32, [1]> out) → void {
    let f32 bias ← 2.0
    let f32 result ← reduce via sum from xs at [i, j] thread lane let x {
        mut f32 t ← x * scale + ys[[i, j]]
        for range 0 ‥ 3 let r {
            t ← t + bias
        }
        if i ≡ 0 and j ≺ 4 {
            t ← t * 2.0
        } else {
            t ← t + 1.0
        }
        return t
    }
    out[0] ← result
}
fn read(ref tensor<f32, [1]> out) → f32 { return out[0] }
main {
    mut tensor<f32, [3, 11]> xs ← tf32[3, 11] {}
    mut tensor<f32, [3, 11]> ys ← tf32[3, 11] {}
    mut tensor<f32, [1]> out ← tf32[1] {}
    for range 0 ‥ 3 let i {
        for range 0 ‥ 11 let j {
            xs[[i, j]] ← 1.0
            ys[[i, j]] ← 2.0
        }
    }
    total(xs, ys, 1.5, mut out)
    print read(ref out)
}
"#;
    let code = emitted(source);
    assert!(code.contains("static float faber_grid_term_"), "{code}");
    assert!(code.contains("capture_"), "{code}");
    assert!(!code.contains("faber_grid_parallel("), "{code}");
    assert!(!code.contains("faber_grid_terms_"), "{code}");
    for workers in [1, 2, 3, 8, 17] {
        assert_eq!(
            run_c_with_worker_count(
                source,
                HostWorkerCount::Fixed(NonZeroU32::new(workers).unwrap())
            ),
            "380.5\n"
        );
    }
}

#[test]
fn float_grid_empty_and_partial_final_block_have_no_padded_terms() {
    let source = r#"
@ public
kernel empty_sum(tensor<f32, [0]> xs) → f32 {
    return reduce via sum from xs at [i] thread lane let x { return x }
}
@ public
kernel empty_product(tensor<f32, [0]> xs) → f32 {
    return reduce via product from xs at [i] thread lane let x { return x }
}
@ public
kernel tail(tensor<f64, [2051]> xs) → f64 {
    return reduce via sum from xs at [i] thread lane let x {
        mut f64 t ← x
        for exclusive 2 {
            t ← t + 1.0
        }
        return t
    }
}
main {
    let tensor<f32, [0]> empty ← tf32[0] {}
    let tensor<f64, [2051]> xs ← tf64[2051] {}
    print empty_sum(empty)
    print empty_product(empty)
    print tail(xs)
}
"#;
    for workers in [1, 2, 3, 8, 17] {
        assert_eq!(
            run_c_with_worker_count(
                source,
                HostWorkerCount::Fixed(NonZeroU32::new(workers).unwrap())
            ),
            "0.0\n1.0\n4102.0\n"
        );
    }
}

#[test]
fn unverified_kernel_lane_and_fault_protocols_fail_closed() {
    // Vector locals are inline carriers in lane callbacks, with no arena ownership.
    let vector_local = r#"
@ public
kernel vector_local(tensor<i32, [4]> src, mut tensor<i32, [4]> out) → void {
    for from src at [i] thread lane let x {
        let vector<i32, size 4> kept ← [1, 2, 3, 4] ↦ vector<i32, size 4>
        out[[i]] ← x + kept[1]
    }
}
main {
    mut tensor<i32, [4]> src ← ti32[4] {}
    mut tensor<i32, [4]> out ← ti32[4] {}
    for range 0 ‥ 4 let i { src[[i]] ← i + 1 }
    vector_local(src, mut out)
    for range 0 ‥ 4 let i { print out[[i]] }
}
"#;
    assert_eq!(
        run_c_with_worker_count(
            vector_local,
            HostWorkerCount::Fixed(NonZeroU32::new(2).expect("positive worker count"))
        ),
        "3\n4\n5\n6\n"
    );
    let failable_lane = r#"
@ public
kernel total(tensor<i32, [4]> xs, mut tensor<i32, [4]> out) → void ⇥ string {
    for from xs at [i] thread lane let x {
        out[[i]] ← x
        if i ≡ 2 { throw "lane two" }
    }
}
main {
    mut tensor<i32, [4]> xs ← ti32[4] {}
    mut tensor<i32, [4]> out ← ti32[4] {}
    for range 0 ‥ 4 let i { xs[[i]] ← i + 1 }
    do all { total(xs, mut out) }
    catch err { print err }
    print out[[2]]
    print out[[3]]
}
"#;
    for workers in [1, 2, 7] {
        assert_eq!(
            crate::test_support::run_c_with_worker_count(
                failable_lane,
                HostWorkerCount::Fixed(NonZeroU32::new(workers).unwrap())
            ),
            "lane two\n3\n0\n",
            "failable lane channel with {workers} workers"
        );
    }
    let result = crate::test_support::compile_c(
        "unverified-call.fab",
        &crate::test_support::inline(
            r#"
kernel total(tensor<f32, [4]> xs) → f32 {
    return reduce via sum from xs at [i] thread lane let x { return x.sin() }
}
main { }
"#,
        ),
    );
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|d| d.code == Some("SEM010")
            && d.args
                .iter()
                .any(|a| a.name == "issue" && a.value == "reducta_body_context")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn integer_grid_sum_and_ordered_extrema_fold_at_every_worker_count() {
    let source = r#"
@ public
kernel total(tensor<i32, [4]> xs) → i32 {
    return reduce via sum from xs at [i] thread lane let x { return x }
}
@ public
kernel top_index(tensor<f32, [4]> xs) → i32 {
    return reduce via argmax from xs at [i] thread lane let x { return x }
}
@ public
kernel top_value(tensor<f32, [4]> xs) → f32 {
    return reduce via max from xs at [i] thread lane let x { return x }
}
@ public
kernel bottom_index(tensor<f32, [4]> xs) → i32 {
    return reduce via argmin from xs at [i] thread lane let x { return x }
}
@ public
kernel bottom_value(tensor<f32, [4]> xs) → f32 {
    return reduce via min from xs at [i] thread lane let x { return x }
}
main {
    mut tensor<i32, [4]> ints ← ti32[4] {}
    ints[[0]] ← 1
    ints[[1]] ← 2
    ints[[2]] ← 3
    ints[[3]] ← 4
    mut tensor<f32, [4]> xs ← tf32[4] {}
    xs[[0]] ← 1.0
    xs[[1]] ← 5.0
    xs[[2]] ← 5.0
    xs[[3]] ← -2.0
    print total(ints)
    print top_index(xs)
    print top_value(xs)
    print bottom_index(xs)
    print bottom_value(xs)
}
"#;
    for workers in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(
                source,
                HostWorkerCount::Fixed(NonZeroU32::new(workers).unwrap())
            ),
            "10\n1\n5.0\n3\n-2.0\n",
            "exact and ordered grid folds with {workers} workers"
        );
    }
}

#[test]
fn integer_and_ordered_corpus_programs_keep_their_exact_output() {
    let integer_sum = r#"
@ public
kernel grid_sum(tensor<i32, [32, 40]> grid, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via sum from grid at [i, j] thread lane let v {
        return v
    }
}

main {
    mut tensor<i32, [32, 40]> grid ← ti32[32, 40] {}
    mut tensor<i32, [1]> out ← ti32[1] {}

    for range 0 ‥ 32 let i {
        for range 0 ‥ 40 let j {
            grid[[i, j]] ← (i * 40 + j + 3) % 17 - 8
        }
    }

    grid_sum(grid, mut out)

    print out[[0]]
}
"#;
    let ordered = r#"
@ public
kernel top_index(tensor<f32, [2048]> values, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via argmax from values at [i] thread lane let v {
        return v
    }
}

@ public
kernel top_value(tensor<f32, [2048]> values, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via max from values at [i] thread lane let v {
        return v
    }
}

@ public
kernel bottom_index(tensor<f32, [2048]> values, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via argmin from values at [i] thread lane let v {
        return v
    }
}

@ public
kernel bottom_value(tensor<f32, [2048]> values, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via min from values at [i] thread lane let v {
        return v
    }
}

main {
    mut tensor<f32, [2048]> values ← tf32[2048] {}
    mut tensor<i32, [1]> arg_top ← ti32[1] {}
    mut tensor<f32, [1]> max_top ← tf32[1] {}
    mut tensor<i32, [1]> arg_bottom ← ti32[1] {}
    mut tensor<f32, [1]> min_bottom ← tf32[1] {}

    for range 0 ‥ 2048 let i {
        values[[i]] ← 0.0
    }

    values[[1023]] ← 9.0
    values[[1500]] ← 9.0
    values[[2047]] ← 9.0
    values[[1024]] ← -9.0
    values[[2000]] ← -9.0

    top_index(values, mut arg_top)
    top_value(values, mut max_top)
    bottom_index(values, mut arg_bottom)
    bottom_value(values, mut min_bottom)

    print arg_top[0]
    print max_top[0]
    print arg_bottom[0]
    print min_bottom[0]
}
"#;
    for workers in [1, 2, 7] {
        let worker_count = HostWorkerCount::Fixed(NonZeroU32::new(workers).unwrap());
        assert_eq!(
            run_c_with_worker_count(integer_sum, worker_count),
            "-15\n",
            "integer corpus grid sum with {workers} workers"
        );
        assert_eq!(
            run_c_with_worker_count(ordered, worker_count),
            "1023\n9.0\n1024\n-9.0\n",
            "ordered corpus grid folds with {workers} workers"
        );
    }
}

#[test]
fn grid_reduction_outside_the_exact_fold_keeps_named_refusals() {
    assert_eq!(
        crate::test_support::rejected(
            "kernel total(tensor<i32, [4]> xs) → i32 {\n    return reduce via product from xs at [i] thread lane let x { return x }\n}\nmain { }"
        ),
        "integer grid product outside the C exact fold"
    );
    assert_eq!(
        crate::test_support::rejected(
            "kernel total(tensor<f32, [4]> xs) → bool {\n    return reduce via all from xs at [i] thread lane let x { return x ≻ 0.0 }\n}\nmain { }"
        ),
        "grid reduction outside the C floating subset"
    );
}

#[test]
fn grid_runtime_boundary_and_visit_count_regressions() {
    assert_eq!(
        crate::test_support::run_c_code(include_str!(
            "../../../runtime/c/tests/grid_reduce_test.c"
        )),
        ""
    );
}

#[test]
fn lane_launch_runtime_chunk_pool_and_independence_regressions() {
    assert_eq!(
        crate::test_support::run_c_code(include_str!(
            "../../../runtime/c/tests/lane_launch_test.c"
        )),
        ""
    );
}

#[test]
fn lane_launch_requests_its_runtime_header_once() {
    let mut support = crate::helpers::Support::default();
    support.need(crate::helpers::Helper::LaneLaunch);
    let text = support.text(false);
    assert_eq!(
        text.matches("#include \"faber_lane_launch.h\"").count(),
        1,
        "{text}"
    );
    assert!(!support.uses_arena());
}

#[test]
fn ordered_grid_reduction_compiles_under_strict_c11_pedantic() {
    let source = r#"
@ public
kernel top_index(tensor<f32, [4]> xs, mut tensor<i32, [1]> out) → void {
    out[0] ← reduce via argmax from xs at [i] thread lane let x { return x }
}
main {
    mut tensor<f32, [4]> xs ← tf32[4] {}
    mut tensor<i32, [1]> out ← ti32[1] {}
    xs[[0]] ← 1.0
    xs[[1]] ← 3.0
    xs[[2]] ← 3.0
    xs[[3]] ← 2.0
    top_index(xs, mut out)
    print out[0]
}
"#;
    let code = crate::test_support::program("ordered_grid_c11.fab", source);
    assert!(code.contains("FABER_GRID_REDUCE(ordered_"), "{code}");
    let directory =
        std::env::temp_dir().join(format!("radix-hir-c-ordered-strict-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("create strict-compile directory");
    let c_source = directory.join("main.c");
    let artifact = directory.join("main");
    std::fs::write(&c_source, code).expect("write strict-compile source");
    let runtime = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = std::process::Command::new(compiler)
        .args([
            "-std=c11",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-variable",
            "-pthread",
        ])
        .arg("-I")
        .arg(&runtime)
        .arg(&c_source)
        .arg("-lm")
        .arg("-o")
        .arg(&artifact)
        .output()
        .expect("run C compiler for strict compile");
    let stderr = String::from_utf8_lossy(&build.stderr).into_owned();
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        build.status.success(),
        "strict C11 pedantic compilation of ordered grid reduction failed:\n{stderr}"
    );
}

#[test]
fn presentation_free_integer_range_product() {
    use radix_codegen_shared::Codegen;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "main {\n    let int n ← -2\n    print reduce via product exclusive n let i { return i + 1 }\n    print reduce via product inclusive 0 let j { return j + 2 }\n    print reduce via product from 3 … 1 let k { return k }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let analyzed = analyze_source(&session, "product.fab", &source, AnalyzeRequest::default())
        .expect("analyze product");
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit presentation-free product")
        .code;
    assert_eq!(crate::test_support::run_c_code(&code), "1\n2\n6\n");
}

#[test]
fn filtered_range_product_skips_excluded_terms() {
    assert_eq!(
        crate::test_support::run_c(
            "main { print reduce via product from 1 … 3 let i if i ≻ 1 { return i } }"
        ),
        "6\n"
    );
}

#[test]
fn bodyless_range_sum_and_product_use_the_held_members() {
    let source = "fn bound() → int { print 11\n return -3 }\nmain {\n    print reduce via sum exclusive bound()\n    print reduce via product inclusive bound()\n    print reduce via product inclusive 0\n    print reduce via sum inclusive 4\n    print reduce via product from 3 … 1\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "11\n0\n11\n1\n0\n10\n6\n"
    );
}

// The front end currently refuses a stepped range as a reduction value. Preserve
// the analyzed step from a loop to exercise the semantic HIR caller directly.
fn bodyless_range_with_step(op: &str, bound_value: i32, step_value: i32) -> String {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(&format!(
        "fn bound() → int {{ print 11\n return {bound_value} }}\nfn stride() → int {{ print 22\n return {step_value} }}\nmain {{\n for exclusive bound() step stride() let i {{ print i }}\n print reduce via {op} exclusive bound()\n}}"
    ));
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "step.fab", &source, AnalyzeRequest::default())
        .expect("analyze ranges");
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let S::Expr(loop_expr) = &statements[0].kind else {
        panic!("loop")
    };
    let E::For { iter, .. } = &loop_expr.kind else {
        panic!("range loop")
    };
    let E::Range { step, .. } = &iter.kind else {
        panic!("range")
    };
    let step = step.clone();
    let S::Expr(print) = &mut statements[1].kind else {
        panic!("print")
    };
    let E::Output(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction { source, .. } = &mut args[0].kind else {
        panic!("reduction")
    };
    let E::Range { step: target, .. } = &mut source.kind else {
        panic!("source")
    };
    *target = step;
    statements.remove(0);
    crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit stepped reduction")
        .code
}

#[test]
fn bodyless_empty_reduction_evaluates_step_once() {
    assert_eq!(
        crate::test_support::run_c_code(&bodyless_range_with_step("product", -1, 2)),
        "11\n22\n1\n"
    );
}

#[test]
fn bodyless_empty_reduction_checks_step() {
    let code = bodyless_range_with_step("product", -1, 0);
    assert!(
        code.find("range step must be positive").unwrap()
            < code.find("for (int64_t faber_r").unwrap(),
        "{code}"
    );
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("range step must be positive"));
}

#[test]
fn bodyless_extremum_checks_step_before_empty_walk() {
    assert_eq!(
        crate::test_support::run_c_code(&bodyless_range_with_step("max", -1, 2)),
        "11\n22\nnihil\n"
    );
    assert_eq!(
        crate::test_support::run_c_code(&bodyless_range_with_step("max", 5, 2)),
        "11\n22\n4\n"
    );
    let output = crate::test_support::run_c_output(&bodyless_range_with_step("min", -1, -2));
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("range step must be positive"));
}

#[test]
fn integer_range_extrema_honor_implied_and_explicit_direction() {
    let source = "fn bound() → int { print 11\n return -3 }\nmain {\n let int n ← 4\n let int high ← 3\n print reduce via max exclusive bound()\n print reduce via min inclusive bound()\n print reduce via max inclusive 0\n print reduce via min from 3 … 1\n print reduce via max inclusive n\n print reduce via min from high … 1\n print reduce via max inclusive -1 let i { return i * 2 }\n print reduce via max inclusive 3 let i { return i * 2 }\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "11\nnone\n11\nnone\n0\n1\n4\n1\nnone\n6\n"
    );
}

#[test]
fn range_extrema_evaluate_every_term_and_support_float_terms() {
    let stderr = crate::test_support::run_c_failure(
        "main { print reduce via max from 0 … 2 let i { return i * (10 / (1 - i)) } }",
    );
    assert!(stderr.contains("integer division failed"), "{stderr}");
    assert_eq!(
        crate::test_support::run_c(
            "main { print reduce via min inclusive 2 let i { return 1.5 } }"
        ),
        "1.5\n"
    );
}

#[test]
fn range_extrema_refuse_walk_coordinates() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let session = Session::new(Config::default().with_dev_locale_root());
    let source =
        crate::test_support::inline("main { print reduce via max inclusive 2 let i { return i } }");
    let analyzed =
        analyze_source(&session, "extremum.fab", &source, AnalyzeRequest::default()).unwrap();
    let mut hir = analyzed.hir.clone();
    let S::Expr(print) = &mut hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!("print")
    };
    let E::Output(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction {
        binding,
        walk_coordinates,
        ..
    } = &mut args[0].kind
    else {
        panic!("reduction")
    };
    walk_coordinates.push(binding.unwrap());
    let err = crate::CCodegen::new(&hir, &analyzed.interner)
        .generate(&hir, &analyzed.types, &analyzed.interner)
        .expect_err("walk coordinates remain unsupported");
    assert!(
        err.args.iter().any(|arg| arg.name == "construct"
            && arg.value == "reduction outside the C range-sum subset")
    );
}

#[test]
fn range_reductions_refuse_nonrange_lockstep() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirReductionLockstep, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "main { let tensor<int, [2]> xs ← [1, 2] ↦ tensor<int, [2]>\n print true\n print reduce via sum from xs let i { return i }\n print reduce via sum from 1 … 2 let j { return j } }",
    );
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(radix_module::codegen::Target::HirFaber),
    );
    let analyzed = analyze_source(
        &session,
        "nonrange-lockstep.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .expect("analyze list reduction");
    let mut hir = analyzed.hir.clone();
    let S::Expr(print) = &mut hir.entry.as_mut().unwrap().statements[2].kind else {
        panic!("print")
    };
    let E::Output(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction {
        source,
        binding,
        lockstep,
        ..
    } = &mut args[0].kind
    else {
        panic!("reduction")
    };
    lockstep.push(HirReductionLockstep {
        source: (**source).clone(),
        binding: binding.unwrap(),
        raw_binding: None,
    });
    let err = crate::CCodegen::new(&hir, &analyzed.interner)
        .generate(&hir, &analyzed.types, &analyzed.interner)
        .expect_err("non-range primary lockstep reduction remains refused");
    assert!(
        err.args.iter().any(|arg| arg.name == "construct"
            && arg.value == "reduction outside the C range-sum subset")
    );

    let mut mixed_hir = analyzed.hir.clone();
    let S::Expr(bool_print) = &mut mixed_hir.entry.as_mut().unwrap().statements[1].kind else {
        panic!("boolean")
    };
    let E::Output(_, bool_args) = &mut bool_print.kind else {
        panic!("scribe")
    };
    let boolean = bool_args[0].clone();
    let S::Expr(list_print) = &mut mixed_hir.entry.as_mut().unwrap().statements[2].kind else {
        panic!("list reduction")
    };
    let E::Output(_, list_args) = &mut list_print.kind else {
        panic!("scribe")
    };
    let E::Reduction {
        binding, lockstep, ..
    } = &mut list_args[0].kind
    else {
        panic!("reduction")
    };
    lockstep.push(HirReductionLockstep {
        source: boolean.clone(),
        binding: binding.unwrap(),
        raw_binding: None,
    });
    let err = crate::CCodegen::new(&mixed_hir, &analyzed.interner)
        .generate(&mixed_hir, &analyzed.types, &analyzed.interner)
        .expect_err("non-iterable companion on a non-range primary remains refused");
    assert!(
        err.args.iter().any(|arg| arg.name == "construct"
            && arg.value == "reduction outside the C range-sum subset")
    );

    // A plain un-threaded tensor reduction is not in the C subset, so the
    // range-led refusal is checked on a source that stops at the planted head.
    let bare = analyze_source(
        &session,
        "range-led-companion.fab",
        &crate::test_support::inline(
            "main { print true\n print reduce via sum from 1 … 2 let j { return j } }",
        ),
        AnalyzeRequest::default(),
    )
    .expect("analyze range reduction");
    let mut bare_hir = bare.hir.clone();
    let S::Expr(bare_print) = &mut bare_hir.entry.as_mut().unwrap().statements[1].kind else {
        panic!("range reduction")
    };
    let E::Output(_, bare_args) = &mut bare_print.kind else {
        panic!("scribe")
    };
    let E::Reduction {
        binding: bare_binding,
        lockstep: bare_lockstep,
        ..
    } = &mut bare_args[0].kind
    else {
        panic!("reduction")
    };
    bare_lockstep.push(HirReductionLockstep {
        source: boolean,
        binding: bare_binding.unwrap(),
        raw_binding: None,
    });
    let err = crate::CCodegen::new(&bare_hir, &bare.interner)
        .generate(&bare_hir, &bare.types, &bare.interner)
        .expect_err("non-iterable companion remains refused for a range-led reduction");
    assert!(
        err.args.iter().any(|arg| arg.name == "construct"
            && arg.value == "lockstep source that is not a list or range")
    );
}

#[test]
fn floating_tensor_scalar_reductions() {
    let source = r#"
fn sum(tensor<f32, [4]> xs) → f32 {
    return reduce via sum from xs let x { return x }
}
fn product(tensor<f64, [4]> xs) → f64 {
    return reduce via product from xs let x { return x }
}
main {
    let tensor<f32, [4]> xs ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tensor<f64, [4]> ys ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f64, [4]>
    print sum(xs)
    print product(ys)
}
"#;
    assert_eq!(crate::test_support::run_c(source), "10.0\n24.0\n");
}

#[test]
fn floating_tensor_rank_two_fold_is_refused_by_name() {
    let source = "main { let tensor<f32, [2, 2]> xs ← tf32[2, 2] {}\n print reduce via sum from xs at [i, j] let x { return x } }";
    assert_eq!(
        crate::test_support::rejected(source),
        "floating tensor reduction outside rank one"
    );
}

#[test]
fn floating_tensor_fold_uses_strides_and_f32_rounding() {
    let source = r#"
main {
    let tensor<f32, [6]> xs ← [100000000.0, 99.0, 1.0, 99.0, -100000000.0, 99.0] ↦ tensor<f32, [6]>
    let tensor<f32, [3]> view ← xs.slice(0, 6, 2)
    print reduce via sum from view let x { return x }
}
"#;
    assert_eq!(crate::test_support::run_c(source), "0.0\n");
}

#[test]
fn filtered_floating_tensor_reductions_use_coordinates_and_skip_terms() {
    let source = r#"
main {
    let tensor<f32, [4]> xs ← [0.0, 1.0, 2.0, 3.0] ↦ tensor<f32, [4]>
    let tensor<f32, [0]> empty ← tf32[0] {}
    print reduce via sum from xs at [i] let x if i ≻ 0 { let f32 divisor ← x
        return 12.0 / divisor }
    print reduce via sum from empty
    print reduce via product from empty
    print reduce via product from empty let x if x ≻ 0.0 { return x }
    print reduce via sum from xs at [i] let x { let int n ← i + 1
        return n }
    print reduce via count from xs at [i] let x if i ≻ 1 { return x ≻ 2.0 }
    print reduce via all from empty let x if x ≻ 0.0 { return false }
    print reduce via any from empty let x if x ≻ 0.0 { return true }
}
"#;
    assert_eq!(
        crate::test_support::run_c(source),
        "22.0\n0.0\n1.0\n1.0\n10\n1\ntrue\nfalse\n"
    );
}

#[test]
fn floating_tensor_reference_cases_run_on_c() {
    for (name, source, expected) in [
        (
            "no-apud.fab",
            include_str!("../../../corpus/reference/concept/summa/no-apud.fab"),
            "36.0\n",
        ),
        (
            "max-min.fab",
            include_str!("../../../corpus/reference/concept/summa/max-min.fab"),
            "4.0\n1.0\n4.0\nnone\n",
        ),
        (
            "summa-en-no-thread.fab",
            include_str!("../../../corpus/reference/concept/summa/summa-en-no-thread.fab"),
            "10.0\n",
        ),
        (
            "summa.fab",
            include_str!("../../../corpus/reference/concept/summa/summa.fab"),
            "36.0\n36.0\n44.0\n",
        ),
        (
            "reducta-glyph-en.fab",
            include_str!("../../../corpus/reference/concept/reducta-glyph-en/reducta-glyph-en.fab"),
            "20.0\n120.0\ntrue\ntrue\n14\n0\n0\n0\n1\n",
        ),
        (
            "reducta-glyph-la.fab",
            include_str!("../../../corpus/reference/concept/reducta-glyph-la/reducta-glyph-la.fab"),
            "20.0\n120.0\nverum\nverum\n14\n0\n0\n0\n1\n",
        ),
        (
            "reducta-ops-en.fab",
            include_str!("../../../corpus/reference/concept/reducta-ops-en/reducta-ops-en.fab"),
            "18.0\n2\ntrue\nfalse\n3.0\n",
        ),
        (
            "reducta-ops.fab",
            include_str!("../../../corpus/reference/concept/reducta-ops/reducta-ops.fab"),
            "9.0\n18.0\n3.0\n1.0\nnihil\n2\nverum\nfalsum\nverum\nfalsum\n13.0\n",
        ),
    ] {
        let code = crate::test_support::program(name, source);
        assert_eq!(crate::test_support::run_c_code(&code), expected, "{name}");
    }
}

#[test]
fn range_extrema_preserve_wide_integer_results() {
    let source = "main {\n print reduce via max from 9223372036854775805 … 9223372036854775807 with 10 … 12 let i with j { return i + j }\n print reduce via min from 9223372036854775805 … 9223372036854775807 with 10 … 12 let i with j { return i + j }\n}";
    use radix_codegen_shared::Codegen;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(radix_module::codegen::Target::HirFaber),
    );
    let analyzed = analyze_source(
        &session,
        "wide-extrema.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap();
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "9223372036854775819\n9223372036854775815\n"
    );
}

#[test]
fn implied_lockstep_reductions() {
    use radix_codegen_shared::Codegen;
    use radix_hir::HirExpressionKind as E;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = "main {\n print reduce via sum from 1 … 3 with 10 … 12 let i with j { return i + j }\n print reduce via product from 1 … 3 with 10 … 12 let i with j { return i * j }\n print reduce via max from 1 … 3 with 10 … 12 let i with j { return i + j }\n print reduce via min from 1 … 3 with 10 … 12 let i with j { return i + j }\n print reduce via count from 1 … 3 with 10 … 12 let i with j { return i ≺ j }\n print reduce via all from 1 … 3 with 10 … 12 let i with j { return i ≺ j }\n print reduce via any from 1 … 3 with 10 … 12 let i with j { return i ≡ 2 }\n print reduce via first from 1 … 3 with 10 … 12 let i with j { return i ≡ 2 }\n}";
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(radix_module::codegen::Target::HirFaber),
    );
    let analyzed = analyze_source(
        &session,
        "lockstep-reduction.fab",
        source,
        AnalyzeRequest::default(),
    )
    .expect("semantic checking admits range-led lockstep reductions");
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit range-led lockstep reductions")
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "39\n7920\n15\n11\n3\nverum\nverum\n2\n"
    );

    let mut empty = analyzed.hir.clone();
    for statement in 0..8 {
        let E::Reduction {
            source, lockstep, ..
        } = &mut reduction_mut(&mut empty, statement).kind
        else {
            panic!("reduction")
        };
        for range in std::iter::once(source.as_mut())
            .chain(lockstep.iter_mut().map(|extra| &mut extra.source))
        {
            let E::Range {
                start, end, kind, ..
            } = &mut range.kind
            else {
                panic!("range")
            };
            let E::Literal(radix_hir::HirLiteral::Int(start_value)) = start.kind else {
                panic!("integer start")
            };
            integer(end, start_value);
            *kind = radix_hir::HirRangeKind::Exclusive;
        }
    }
    let optional = reduction_mut(&mut empty, 7).ty;
    reduction_mut(&mut empty, 2).ty = optional;
    reduction_mut(&mut empty, 3).ty = optional;
    let code = crate::CCodegen::new(&empty, &analyzed.interner)
        .generate(&empty, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "0\n1\nnihil\nnihil\n0\nverum\nfalsum\nnihil\n"
    );

    fn reduction_mut(
        module: &mut radix_hir::HirModule,
        statement: usize,
    ) -> &mut radix_hir::HirExpression {
        use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
        let S::Expr(print) = &mut module.entry.as_mut().unwrap().statements[statement].kind else {
            panic!("print")
        };
        let E::Output(_, args) = &mut print.kind else {
            panic!("scribe")
        };
        &mut args[0]
    }
    fn integer(expr: &mut radix_hir::HirExpression, value: u64) {
        let radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(current)) =
            &mut expr.kind
        else {
            panic!("integer range bound")
        };
        *current = value;
    }
    fn explicit_descending(range: &mut radix_hir::HirExpression) {
        let radix_hir::HirExpressionKind::Range {
            start,
            end,
            kind,
            implied_start,
            ..
        } = &mut range.kind
        else {
            panic!("range")
        };
        integer(start, 3);
        integer(end, 1);
        *kind = radix_hir::HirRangeKind::Exclusive;
        *implied_start = false;
    }

    // Source-level two-bound companions are admitted and emitted; the cloned HIR below
    // changes them to descending axes to exercise the preserved explicit direction.
    let mut descending = analyzed.hir.clone();
    let radix_hir::HirExpressionKind::Reduction {
        source, lockstep, ..
    } = &mut reduction_mut(&mut descending, 0).kind
    else {
        panic!("reduction")
    };
    explicit_descending(source);
    explicit_descending(&mut lockstep[0].source);
    let code = crate::CCodegen::new(&descending, &analyzed.interner)
        .generate(&descending, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "10\n7920\n15\n11\n3\nverum\nverum\n2\n"
    );

    let mut mismatched = analyzed.hir.clone();
    let radix_hir::HirExpressionKind::Reduction { lockstep, .. } =
        &mut reduction_mut(&mut mismatched, 0).kind
    else {
        panic!("reduction")
    };
    let radix_hir::HirExpressionKind::Range { end, .. } = &mut lockstep[0].source.kind else {
        panic!("range")
    };
    integer(end, 2);
    let code = crate::CCodegen::new(&mismatched, &analyzed.interner)
        .generate(&mismatched, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("iteration sources must have equal length")
    );

    let mut extreme_lengths = analyzed.hir.clone();
    let radix_hir::HirExpressionKind::Reduction {
        source, lockstep, ..
    } = &mut reduction_mut(&mut extreme_lengths, 0).kind
    else {
        panic!("reduction")
    };
    let radix_hir::HirExpressionKind::Range { end, .. } = &mut source.kind else {
        panic!("range")
    };
    integer(end, u64::MAX);
    let radix_hir::HirExpressionKind::Range { end, .. } = &mut lockstep[0].source.kind else {
        panic!("range")
    };
    integer(end, u64::MAX - 1);
    let code = crate::CCodegen::new(&extreme_lengths, &analyzed.interner)
        .generate(&extreme_lengths, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("iteration sources must have equal length")
    );

    let mut bad_step = analyzed.hir.clone();
    let radix_hir::HirExpressionKind::Reduction {
        source, lockstep, ..
    } = &mut reduction_mut(&mut bad_step, 0).kind
    else {
        panic!("reduction")
    };
    let radix_hir::HirExpressionKind::Range { end, kind, .. } = &mut source.kind else {
        panic!("range")
    };
    integer(end, 1); // Empty primary axis must not hide the companion's invalid step.
    *kind = radix_hir::HirRangeKind::Exclusive;
    let mut step = (**end).clone();
    integer(&mut step, 0);
    let radix_hir::HirExpressionKind::Range { step: written, .. } = &mut lockstep[0].source.kind
    else {
        panic!("range")
    };
    *written = Some(Box::new(step));
    let code = crate::CCodegen::new(&bad_step, &analyzed.interner)
        .generate(&bad_step, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("range step must be positive"));

    // A third axis must be validated even when both earlier axes are empty.
    let mut late_bad_step = bad_step.clone();
    let E::Reduction { lockstep, .. } = &mut reduction_mut(&mut late_bad_step, 0).kind else {
        panic!("reduction")
    };
    let invalid = lockstep[0].clone();
    let E::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &mut lockstep[0].source.kind
    else {
        panic!("range")
    };
    let E::Literal(radix_hir::HirLiteral::Int(start_value)) = start.kind else {
        panic!("integer start")
    };
    integer(end, start_value);
    *kind = radix_hir::HirRangeKind::Exclusive;
    *step = None;
    lockstep.push(invalid);
    let code = crate::CCodegen::new(&late_bad_step, &analyzed.interner)
        .generate(&late_bad_step, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("range step must be positive"));

    // A negative late step takes precedence over an earlier length mismatch.
    let mut negative_step = analyzed.hir.clone();
    let E::Reduction { lockstep, .. } = &mut reduction_mut(&mut negative_step, 0).kind else {
        panic!("reduction")
    };
    lockstep.push(lockstep[0].clone());
    let E::Range { end, .. } = &mut lockstep[0].source.kind else {
        panic!("range")
    };
    integer(end, 2);
    let E::Range { end, step, .. } = &mut lockstep[1].source.kind else {
        panic!("range")
    };
    let mut negative = (**end).clone();
    negative.kind = E::Unary(radix_hir::HirUnOp::Neg, Box::new(negative.clone()));
    *step = Some(Box::new(negative));
    let code = crate::CCodegen::new(&negative_step, &analyzed.interner)
        .generate(&negative_step, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("range step must be positive"));

    // A mismatch in the third axis must not be overlooked.
    let mut late_mismatch = analyzed.hir.clone();
    let E::Reduction { lockstep, .. } = &mut reduction_mut(&mut late_mismatch, 0).kind else {
        panic!("reduction")
    };
    lockstep.push(lockstep[0].clone());
    let E::Range { end, .. } = &mut lockstep[1].source.kind else {
        panic!("range")
    };
    integer(end, 2);
    let code = crate::CCodegen::new(&late_mismatch, &analyzed.interner)
        .generate(&late_mismatch, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("iteration sources must have equal length")
    );

    let mut bodyless = analyzed.hir.clone();
    {
        let radix_hir::HirExpressionKind::Reduction { binding, body, .. } =
            &mut reduction_mut(&mut bodyless, 0).kind
        else {
            panic!("reduction")
        };
        *binding = None;
        *body = None;
        let radix_hir::HirExpressionKind::Reduction { binding, body, .. } =
            &mut reduction_mut(&mut bodyless, 7).kind
        else {
            panic!("reduction")
        };
        *binding = None;
        *body = None;
    }
    let code = crate::CCodegen::new(&bodyless, &analyzed.interner)
        .generate(&bodyless, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "6\n7920\n15\n11\n3\nverum\nverum\n1\n"
    );
    {
        let radix_hir::HirExpressionKind::Reduction {
            source, lockstep, ..
        } = &mut reduction_mut(&mut bodyless, 7).kind
        else {
            panic!("reduction")
        };
        for range in std::iter::once(source.as_mut())
            .chain(lockstep.iter_mut().map(|extra| &mut extra.source))
        {
            let radix_hir::HirExpressionKind::Range {
                start, end, kind, ..
            } = &mut range.kind
            else {
                panic!("range")
            };
            let radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(start_value)) =
                start.kind
            else {
                panic!("integer start")
            };
            integer(end, start_value);
            *kind = radix_hir::HirRangeKind::Exclusive;
        }
    }
    let code = crate::CCodegen::new(&bodyless, &analyzed.interner)
        .generate(&bodyless, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "6\n7920\n15\n11\n3\nverum\nverum\nnihil\n"
    );
}

#[test]
fn implied_lockstep_reductions_exclusive_source() {
    let source = "main {\n print reduce via sum exclusive 3 with exclusive 3 let i with j { return i + j }\n print reduce via sum exclusive 0 with exclusive 0 let i with j { return i + j }\n print reduce via all exclusive 0 with exclusive 0 let i with j { return i ≺ j }\n}";
    use radix_codegen_shared::Codegen;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(radix_module::codegen::Target::HirFaber),
    );
    let analyzed = analyze_source(
        &session,
        "lockstep-exclusive.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap();
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(crate::test_support::run_c_code(&code), "6\n0\nverum\n");
    // The frontend refuses a literal mismatch, so exercise the shared walker
    // with a checked reduction whose primary range is made statically empty.
    let mut mismatch = analyzed.hir.clone();
    let radix_hir::HirStatementKind::Expr(print) =
        &mut mismatch.entry.as_mut().unwrap().statements[0].kind
    else {
        panic!("print")
    };
    let radix_hir::HirExpressionKind::Output(_, args) = &mut print.kind else {
        panic!("output")
    };
    let radix_hir::HirExpressionKind::Reduction { source, .. } = &mut args[0].kind else {
        panic!("reduction")
    };
    let radix_hir::HirExpressionKind::Range { end, .. } = &mut source.kind else {
        panic!("range")
    };
    end.kind = radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0));
    let code = crate::CCodegen::new(&mismatch, &analyzed.interner)
        .generate(&mismatch, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert_eq!(output.status.code(), Some(70));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("iteration sources must have equal length")
    );
}

#[test]
fn mixed_source_lockstep_reductions_execute_both_orders() {
    use radix_codegen_shared::Codegen;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    let source = "main {\n let tensor<int, [3]> xs ← [1, 2, 3] ↦ tensor<int, [3]>\n print reduce via sum from xs with exclusive 3 let i with j { return i + j }\n print reduce via sum exclusive 3 with xs let j with i { return i + j }\n print reduce via max from xs with exclusive 3 let i with j { return i - j }\n print reduce via count from xs with exclusive 3 let i with j { return i ≻ j }\n print reduce via first from xs with exclusive 3 let i with j { return i ≻ 1 }\n print reduce via first exclusive 3 with xs let j with i { return i ≻ 1 }\n}";
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(radix_module::codegen::Target::HirFaber),
    );
    let analyzed = analyze_source(
        &session,
        "lockstep-mixed.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap();
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(crate::test_support::run_c_code(&code), "9\n9\n1\n3\n2\n1\n");

    // A static length mismatch between the tensor and its range companion is
    // refused as `E0924` with both lengths before any target sees the head.
    let mismatch = "main {\n let tensor<int, [2]> ys ← [1, 2] ↦ tensor<int, [2]>\n print reduce via sum from ys with exclusive 3 let i with j { return i + j }\n}";
    let mismatched = analyze_source(
        &session,
        "lockstep-mismatch.fab",
        mismatch,
        AnalyzeRequest::default(),
    );
    let Err(diagnostics) = mismatched else {
        panic!("static mismatch is refused")
    };
    let diagnostic = diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
        })
        .expect("E0924");
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "expected" && arg.value == "2")
            && diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "actual" && arg.value == "3"),
        "{diagnostic:?}"
    );
}

#[test]
fn implied_lockstep_reduction_bounds_and_steps_evaluate_once() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = "fn bound() → int { print 7\n return 3 }\nfn stride() → int { print 8\n return 1 }\nmain { let int end ← bound()\n let int step ← stride()\n print reduce via sum exclusive 3 with exclusive 3 let i with j { return i + j } }";
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(radix_module::codegen::Target::HirFaber),
    );
    let mut analyzed = analyze_source(
        &session,
        "held-lockstep.fab",
        source,
        AnalyzeRequest::default(),
    )
    .expect("analyze range lockstep");
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let S::Local(end_local) = &statements[0].kind else {
        panic!("end local")
    };
    let end = end_local.init.clone().unwrap();
    let S::Local(step_local) = &statements[1].kind else {
        panic!("step local")
    };
    let step = step_local.init.clone().unwrap();
    let S::Expr(print) = &mut statements[2].kind else {
        panic!("print")
    };
    let E::Output(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction {
        source, lockstep, ..
    } = &mut args[0].kind
    else {
        panic!("reduction")
    };
    for range in
        std::iter::once(source.as_mut()).chain(lockstep.iter_mut().map(|extra| &mut extra.source))
    {
        let E::Range {
            end: bound,
            step: stride,
            ..
        } = &mut range.kind
        else {
            panic!("range")
        };
        **bound = end.clone();
        *stride = Some(Box::new(step.clone()));
    }
    statements.drain(..2);
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(crate::test_support::run_c_code(&code), "7\n8\n7\n8\n6\n");
}

#[test]
fn range_product_evaluates_every_term_and_traps_exact_overflow() {
    let stderr = crate::test_support::run_c_failure(
        "main { print reduce via product from 0 … 2 let i { return i * (10 / (1 - i)) } }",
    );
    assert!(stderr.contains("integer division failed"), "{stderr}");
    let stderr = crate::test_support::run_c_failure(
        "main { print reduce via product inclusive 2 let i { return 9223372036854775807 } }",
    );
    assert!(stderr.contains("overflow"), "{stderr}");
}

#[test]
fn floating_range_folds_and_extrema() {
    let source = "main {\n print reduce via product inclusive 2 let i { return 1.5 }\n print reduce via sum from 0 ‥ 4 let i { return (i ↦ f64) * 0.5 }\n print reduce via max from 0 ‥ 2 let i { return i ≡ 0 ✓ NaN ✗ 1.0 }\n print reduce via min from 0 ‥ 2 let i { return i ≡ 0 ✓ NaN ✗ 1.0 }\n}";
    assert_eq!(crate::test_support::run_c(source), "3.375\n3.0\n1.0\n1.0\n");
}

#[test]
fn boolean_range_reductions_use_ascending_members() {
    use radix_codegen_shared::Codegen;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    let source = crate::test_support::inline(
        "main {\n let int n ← -2\n print reduce via count exclusive n let i { return i ≻ 0 }\n print reduce via all inclusive n let i { return i ≻ 0 }\n print reduce via any inclusive 0 let i { return i ≻ 0 }\n print reduce via all from 2 … 0 let i { return i ≻ 0 }\n print reduce via count inclusive 2 let i { return i ≻ 0 }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let analyzed =
        analyze_source(&session, "boolean.fab", &source, AnalyzeRequest::default()).unwrap();
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "0\nverum\nfalsum\nfalsum\n2\n"
    );
}

#[test]
fn empty_implied_boolean_reductions_keep_identities_and_skip_terms() {
    let source = "main {\n let int n ← -1\n let int zero ← 0\n print reduce via count inclusive n let i { return 1 / i ≻ 0 }\n print reduce via all exclusive zero let i { return 1 / i ≻ 0 }\n print reduce via any inclusive n let i { return 1 / i ≻ 0 }\n print reduce via any inclusive zero let i { return i ≡ 0 }\n print reduce via count from 2 ‥ -1 let i { return i ≻ 0 }\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "0\ntrue\nfalse\ntrue\n2\n"
    );
}

#[test]
fn boolean_range_reductions_do_not_skip_terms_and_apply_filters() {
    let stderr = crate::test_support::run_c_failure(
        "main { print reduce via any inclusive 2 let i { return 1 / (1 - i) ≻ 0 } }",
    );
    assert!(stderr.contains("integer division failed"), "{stderr}");
    assert_eq!(
        crate::test_support::run_c(
            "main { print reduce via count inclusive 2 let i if i ≻ 0 { return true } }"
        ),
        "2\n"
    );
}

#[test]
fn implied_bodyless_count_and_first_fold_the_walked_members() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirReductionOp, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "main {\n print reduce via sum exclusive -3\n print reduce via sum inclusive 0\n print reduce via sum from 3 … 1\n print reduce via max exclusive -1\n print reduce via max inclusive 0\n print reduce via max from 3 … 1\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "bodyless.fab", &source, AnalyzeRequest::default())
        .expect("analyze bodyless reductions");
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let optional = {
        let S::Expr(print) = &statements[3].kind else {
            panic!("print")
        };
        let E::Output(_, args) = &print.kind else {
            panic!("scribe")
        };
        args[0].ty.expect("optional maximum result")
    };
    for (index, statement) in statements.iter_mut().enumerate() {
        let S::Expr(print) = &mut statement.kind else {
            panic!("print")
        };
        let E::Output(_, args) = &mut print.kind else {
            panic!("scribe")
        };
        if index >= 3 {
            args[0].ty = Some(optional);
        }
        let E::Reduction { op, .. } = &mut args[0].kind else {
            panic!("reduction")
        };
        *op = if index < 3 {
            HirReductionOp::Count
        } else {
            HirReductionOp::First
        };
    }
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit bodyless range reductions")
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "0\n1\n3\nnihil\n0\n3\n"
    );
}

#[test]
fn source_level_bodyless_count_and_first_reductions_cover_empty_and_inclusive_zero() {
    let source = "fn bound() → int { print 11\n return -2 }\nmain {\n print reduce via count exclusive bound()\n print reduce via first exclusive bound() let i { return i ≻ 1 }\n print reduce via count inclusive 0\n print reduce via first exclusive -1 let i { return true }\n print reduce via first inclusive 0 let i { return i ≺ 1 }\n print reduce via first inclusive 4 let i { return i ≻ 1 }\n print reduce via first inclusive 4 let i { return false }\n print reduce via first from 3 … 1 let i { return i ≺ 3 }\n print reduce via first exclusive -1\n print reduce via first inclusive 0\n print reduce via first from 3 ‥ 3\n print reduce via first from 3 … 1\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "11\n0\n11\nnone\n1\nnone\n0\n2\nnone\n2\nnone\n0\nnone\n3\n"
    );
}

#[test]
fn source_first_range_evaluates_predicates_after_a_match() {
    let stderr = crate::test_support::run_c_failure(
        "main { print reduce via first inclusive 2 let i { return 1 / (1 - i) ≻ 0 } }",
    );
    assert!(stderr.contains("integer division failed"), "{stderr}");
}

#[test]
fn source_first_empty_range_checks_step_at_entry() {
    let source = "fn bound() → int { print 10\n return -1 }\nfn stride() → int { print 20\n return 2 }\nmain { print reduce via first inclusive bound() step stride() let i { return true } }";
    assert_eq!(crate::test_support::run_c(source), "10\n20\nnone\n");
    let stderr = crate::test_support::run_c_failure(
        "fn stride() → int { return -2 }\nmain { print reduce via first exclusive 0 step stride() let i { return true } }",
    );
    assert!(stderr.contains("range step must be positive"), "{stderr}");
}

#[test]
fn implied_first_range_selects_members_and_evaluates_all_predicates() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{
        HirExpressionKind as E, HirReductionLockstep, HirReductionOp, HirStatementKind as S,
    };
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    // Exercise presentation-independent emission with analyzed range/count HIR
    // and the optional integer type of a range maximum.
    let source = crate::test_support::inline(
        "fn bound() → int { print 11\n return -1 }\nmain {\n print reduce via max inclusive -1\n print reduce via count inclusive bound() let i { return true }\n print reduce via count exclusive 0 let i { return true }\n print reduce via count inclusive 0 let i { return i ≡ 0 }\n print reduce via count from 3 … 0 let i { return i ≺ 3 }\n print reduce via count inclusive 2 let i { return i ≻ 4 }\n print reduce via count inclusive 2 let i { return 1 / (1 - i) ≻ 0 }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed =
        analyze_source(&session, "first.fab", &source, AnalyzeRequest::default()).unwrap();
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let S::Expr(print) = &statements[0].kind else {
        panic!("print")
    };
    let E::Output(_, args) = &print.kind else {
        panic!("scribe")
    };
    let optional = args[0].ty;
    for statement in &mut statements[1..] {
        let S::Expr(print) = &mut statement.kind else {
            panic!("print")
        };
        let E::Output(_, args) = &mut print.kind else {
            panic!("scribe")
        };
        args[0].ty = optional;
        let E::Reduction { op, .. } = &mut args[0].kind else {
            panic!("reduction")
        };
        *op = HirReductionOp::First;
    }
    statements.remove(0);
    let mut trapping = analyzed.hir.clone();
    trapping.entry.as_mut().unwrap().statements.drain(..5);
    analyzed.hir.entry.as_mut().unwrap().statements.pop();
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "11\nnihil\nnihil\n0\n2\nnihil\n"
    );
    let code = crate::CCodegen::new(&trapping, &analyzed.interner)
        .generate(&trapping, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("integer division failed"));

    let S::Expr(print) = &mut trapping.entry.as_mut().unwrap().statements[0].kind else {
        panic!("print")
    };
    let E::Output(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction {
        source, lockstep, ..
    } = &mut args[0].kind
    else {
        panic!("reduction")
    };
    let S::Expr(other_print) = &analyzed.hir.entry.as_ref().unwrap().statements[1].kind else {
        panic!("second reduction")
    };
    let E::Output(_, other_args) = &other_print.kind else {
        panic!("scribe")
    };
    let E::Reduction {
        binding: other_binding,
        ..
    } = &other_args[0].kind
    else {
        panic!("reduction")
    };
    lockstep.push(HirReductionLockstep {
        source: (**source).clone(),
        binding: other_binding.unwrap(),
        raw_binding: None,
    });
    let code = crate::CCodegen::new(&trapping, &analyzed.interner)
        .generate(&trapping, &analyzed.types, &analyzed.interner)
        .expect("first accepts range companions")
        .code;
    let output = crate::test_support::run_c_output(&code);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("integer division failed"));
}

// Direct-entry guard proofs. The reduction dispatch and every independently
// reachable specialization entry call the shared binder-conversion gate, so
// removing any one call site alone fails one of these cases.

use radix_codegen_shared::CodegenError;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};

/// Which binder-conversion field a constructed reduction carries.
#[derive(Clone, Copy, Debug)]
enum CarriedField {
    Prelude,
    RawBinding,
}

/// One specialization entry of the C reduction emitter.
#[derive(Clone, Copy)]
enum ReductionEntry {
    ArgExtremum,
    RangeSum,
    TensorAxis,
    GridFloat,
}

/// A well-typed range-sum reduction, carrying the asked binder-conversion
/// field (or neither). The carried fields are refused before any other read,
/// so the source needs no valid lowering beyond the types.
fn reduction_with(
    carried: Option<CarriedField>,
    interner: &mut radix_lexer::Interner,
) -> HirExpression {
    use radix_hir::{HirStatement, HirStatementKind};
    use radix_lexer::Span;
    use radix_types::{Primitive, TypeTable};

    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let range_ty = types.intervallum(numerus);
    let span = Span::default();
    HirExpression {
        id: HirId(1),
        ty: Some(numerus),
        span,
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(HirExpression {
                id: HirId(2),
                ty: Some(range_ty),
                span,
                kind: HirExpressionKind::Range {
                    start: Box::new(HirExpression {
                        id: HirId(3),
                        ty: Some(numerus),
                        span,
                        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                    }),
                    end: Box::new(HirExpression {
                        id: HirId(4),
                        ty: Some(numerus),
                        span,
                        kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                    }),
                    step: None,
                    step_fact: radix_hir::HirRangeStepFact::Absent,
                    kind: radix_hir::HirRangeKind::Exclusive,
                    implied_start: false,
                },
            }),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((radix_hir::DefId(31), interner.intern("k"))),
            filter: None,
            body: Some(radix_hir::HirBlock {
                statements: vec![HirStatement {
                    id: HirId(32),
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: HirId(30),
                        ty: Some(numerus),
                        span,
                        kind: HirExpressionKind::Path(radix_hir::DefId(31)),
                    })),
                    span,
                }],
                ..Default::default()
            }),
            identity: None,
            mutable: false,
            prelude: match carried {
                Some(CarriedField::Prelude) => vec![HirStatement {
                    id: HirId(99),
                    kind: HirStatementKind::Pass,
                    span,
                }],
                _ => Vec::new(),
            },
            raw_binding: match carried {
                Some(CarriedField::RawBinding) => {
                    Some((radix_hir::DefId(30), interner.intern("raw")))
                }
                _ => None,
            },
        },
    }
}

/// Call one specialization entry directly on the carried reduction, through an
/// emitter built from a hand-constructed module (no dispatch in between).
fn direct_entry_outcome(
    entry: ReductionEntry,
    carried: Option<CarriedField>,
) -> Result<String, CodegenError> {
    use radix_hir::{HirBlock, HirModule, HirStatement, HirStatementKind};
    use radix_lexer::{Interner, Span};
    use radix_types::TypeTable;

    let mut interner = Interner::new();
    let expr = reduction_with(carried, &mut interner);
    let span = Span::default();
    let statement = HirStatement {
        id: HirId(40),
        kind: HirStatementKind::Expr(expr.clone()),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let codegen = crate::CCodegen::new(&hir, &interner);
    let instances = crate::instance::InstanceTable::collect(&hir, &types).unwrap();
    let captured_cells = crate::closure::closure_captured_defs(&hir);
    use crate::{FxHashMap, FxHashSet, Namer, Returns, Support};
    let mut emitter = crate::Emitter {
        names: &codegen.names,
        types: &types,
        instances: &instances,
        subst: None,
        scope: Namer::program_scope(),
        items_scope: Namer::program_scope(),
        locals: FxHashMap::default(),
        range_bounds: FxHashMap::default(),
        functions: FxHashMap::default(),
        scalar_helpers: FxHashMap::default(),
        generator_functions: Vec::new().into_iter().collect(),
        called: FxHashSet::default(),
        current: None,
        entry_args: None,
        uses_args: false,
        fac_exits: Vec::new(),
        carried: Vec::new(),
        unbounded_literals: false,
        support: Support::default(),
        depth: 0,
        loops: 0,
        returns: Returns::Main,
        temps: 0,
        grid_reduction_seq: 0,
        lane_kernel_seq: 0,
        lane_exit: None,
        lane_exit_seq: 0,
        lane_store_log: None,
        lane_slice_views: FxHashMap::default(),
        lane_fault_class: None,
        lane_kernel_helpers: Vec::new(),
        arena: false,
        static_functions: FxHashSet::default(),
        static_closures: FxHashSet::default(),
        in_static_closure: false,
        genera: FxHashMap::default(),
        genus_list_elements: FxHashSet::default(),
        vectors: std::collections::BTreeSet::new(),
        vector_shows: std::collections::BTreeSet::new(),
        matrices: std::collections::BTreeSet::new(),
        matrix_shows: std::collections::BTreeSet::new(),
        shows: Vec::new(),
        fprints: Vec::new(),
        copies: Vec::new(),
        allow_static_stack: false,
        current_sret: None,
        fn_stack_decls: Vec::new(),
        stmt_stack_decls: Vec::new(),
        sret_decls: Vec::new(),
        uses_sret_entry: false,
        uses_borrow_free: false,
        generics: FxHashSet::default(),
        generic_functions: FxHashMap::default(),
        size_param_axes: Vec::new().into_iter().collect(),
        creator_sizes: Default::default(),
        generic_instances: Vec::new(),
        generic_instance_names: FxHashMap::default(),
        function_substs: FxHashMap::default(),
        pending_function_instances: Vec::new(),
        function_instances: FxHashMap::default(),
        next_function_instance: instances.next_free().saturating_sub(1),
        function_instance_floor: 0,
        variants: FxHashMap::default(),
        equals: Vec::new(),
        ref_params: FxHashSet::default(),
        closures: Vec::new(),
        grid_reduction_helpers: Vec::new(),
        thunks: Vec::new(),
        thunk_names: FxHashMap::default(),
        mutable_defs: FxHashSet::default(),
        captured_cells,
        captured_values: Default::default(),
        text_literals: Vec::new(),
        text_literal_index: FxHashMap::default(),
        modular_mode: crate::expr::ModularMode::PreserveWide,
        closure_seq: 0,
        channels: Vec::new(),
        channel_types: FxHashMap::default(),
        channel_handlers: FxHashSet::default(),
        imported_functions: codegen.imported_functions.clone(),
        module_bindings: codegen.module_bindings.clone(),
        exported_functions: codegen.exported_functions.clone(),
        module_only: codegen.module_only,
        package_mode: codegen.package_mode,
        used_imports: Vec::new(),
        used_import_names: FxHashSet::default(),
        cli: codegen.cli.clone(),
        discard_binding_exprs: codegen.discard_binding_exprs.clone(),
        word_routes: codegen.word_routes.clone(),
        cli_bindings: FxHashMap::default(),
        cli_entry_var: None,
        awaiting_async_function: None,
        frame: None,
        generator_frames: Vec::new(),
    };
    let result = match entry {
        ReductionEntry::ArgExtremum => emitter.tensor_arg_extremum_reduction(&expr),
        ReductionEntry::RangeSum => emitter.range_sum_reduction(&expr),
        ReductionEntry::TensorAxis => emitter.tensor_axis_reduction(&expr),
        ReductionEntry::GridFloat => emitter.grid_float_reduction(&expr),
    }?;
    Ok(result.text)
}

fn issue_of(error: &CodegenError) -> &str {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .expect("refusal carries an issue")
}

/// Every specialization entry refuses either carried field by name, and
/// admits a reduction carrying neither (any later failure is that entry's own
/// refusal, not the binder-conversion gate).
#[test]
fn each_specialization_entry_refuses_carried_binder_conversions() {
    const PRELUDE_ISSUE: &str = "c_reduction_prelude_unsupported_not_yet";
    let entries: [(&str, ReductionEntry); 4] = [
        ("arg-extremum", ReductionEntry::ArgExtremum),
        ("range-sum", ReductionEntry::RangeSum),
        ("tensor-axis", ReductionEntry::TensorAxis),
        ("grid-float", ReductionEntry::GridFloat),
    ];
    for (name, entry) in entries {
        for carried in [CarriedField::Prelude, CarriedField::RawBinding] {
            let error = direct_entry_outcome(entry, Some(carried)).unwrap_err();
            assert_eq!(issue_of(&error), PRELUDE_ISSUE, "{name} with {carried:?}");
        }
        // Empty control: the entry proceeds past the gate. The range-sum
        // entry lowers the constructed fold outright; the other entries
        // refuse the hand-built shape by their own rules.
        match direct_entry_outcome(entry, None) {
            Ok(_) => {}
            Err(error) => {
                assert_ne!(
                    issue_of(&error),
                    PRELUDE_ISSUE,
                    "{name}: an empty prelude and no raw binding must not meet the gate"
                );
            }
        }
    }
}

#[test]
fn filtered_integer_tensor_reductions_walk_flat_elements() {
    let source = "main {\n let list<int> values ← [-3, 2, -1, 4, 6]\n let tensor<int, [5]> t ← values ↦ tensor<int, [5]>\n print reduce via sum from t let x if x ≻ 0 { return 2 * x }\n print reduce via product from t let x if x ≻ 0 if x ≺ 5 { return x }\n print reduce via count from t let x if x ≻ 0 { return x ≺ 5 }\n print reduce via all from t let x if x ≻ 0 { return x ≻ 1 }\n print reduce via any from t let x if x ≻ 0 { return x ≻ 10 }\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "24\n8\n2\ntrue\nfalse\n"
    );
}

#[test]
fn filtered_reduction_reference_cases_run_on_c() {
    for (name, source, expected) in [
        (
            "reducta-filter-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-filter-en/reducta-filter-en.fab"
            ),
            "24\n8\ntrue\nfalse\n2\n6\n-99\n12\n12\n",
        ),
        (
            "reducta-filter-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-filter-la/reducta-filter-la.fab"
            ),
            "24\n8\nverum\nfalsum\n2\n6\n-99\n12\n",
        ),
    ] {
        let code = crate::test_support::program(name, source);
        let output =
            crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
        assert!(output.status.success(), "{name}: {:?}", output.stderr);
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            expected,
            "{name}"
        );
    }
}

#[test]
fn filtered_tensor_fold_handles_empty_source() {
    let source = "main {\n let tensor<int, [0]> empty ← ti64[0] {}\n print reduce via sum from empty let x if x ≻ 0 { return x }\n print reduce via product from empty let x if x ≻ 0 { return x }\n print reduce via all from empty let x if x ≻ 0 { return false }\n print reduce via any from empty let x if x ≻ 0 { return true }\n print reduce via count from empty let x if x ≻ 0 { return true }\n}";
    assert_eq!(crate::test_support::run_c(source), "0\n1\ntrue\nfalse\n0\n");
}

#[test]
fn range_fold_body_prefixes_run_for_selected_members() {
    let source = "main {\n print reduce via sum inclusive 3 let k if k ≻ 0 { let int x ← k + 1\n return x }\n print reduce via product inclusive 3 let k { let int x ← k + 1\n return x }\n print reduce via count inclusive 3 let k { let int x ← k + 1\n return x ≻ 2 }\n print reduce via all inclusive 3 let k { let int x ← k + 1\n return x ≻ 0 }\n print reduce via any inclusive 3 let k { let int x ← k + 1\n return x ≡ 3 }\n print reduce via sum inclusive 2 let k { let f64 x ← k ↦ f64\n return x * 0.5 }\n print reduce via sum exclusive 0 let k { let int x ← k + 1\n return x }\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "9\n24\n2\ntrue\ntrue\n1.5\n0\n"
    );
}

#[test]
fn boolean_range_fold_prefixes_run_after_result_is_known() {
    for (op, value) in [("any", "true"), ("all", "false")] {
        let source = format!(
            "main {{ print reduce via {op} inclusive 2 let k {{ let int x ← 1 / (2 - k)\n return {value} }} }}"
        );
        assert!(crate::test_support::run_c_failure(&source).contains("integer division failed"));
    }
}

#[test]
fn filtered_range_folds_skip_terms_and_keep_empty_identities() {
    let source = "main {\n print reduce via sum from 0 … 3 let x if x ≻ 0 { return 12 / x }\n print reduce via count from 0 … 3 let x if x ≻ 9 { return 1 / x ≻ 0 }\n print reduce via all from 0 … 3 let x if x ≻ 9 { return false }\n print reduce via any from 0 … 3 let x if x ≻ 9 { return true }\n}";
    assert_eq!(crate::test_support::run_c(source), "22\n0\ntrue\nfalse\n");
}

#[test]
fn range_reduction_reference_runs_on_c() {
    let source =
        include_str!("../../../corpus/reference/concept/reducta-range-en/reducta-range-en.fab");
    let code = crate::test_support::program("reducta-range-en.fab", source);
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "14\n14\n10\n120\n4\ntrue\nfalse\n4\n8\n1.0\n1.0\nnone\n0\n3.0\n"
    );
}

#[test]
fn filtered_floating_range_reductions_preserve_empty_results() {
    let source = "main {\n let int n ← 0\n print reduce via sum from n ‥ n let i if i ≻ 0 { return 1.5 }\n print reduce via product from n ‥ n let i if i ≻ 0 { return 1.5 }\n print reduce via max from n ‥ n let i if i ≻ 0 { return 1.5 }\n print reduce via min from n ‥ n let i if i ≻ 0 { return 1.5 }\n}";
    assert_eq!(crate::test_support::run_c(source), "0.0\n1.0\nnone\nnone\n");
}

#[test]
fn filtered_tensor_fold_evaluates_source_once_and_skips_terms() {
    let source = "fn source() → tensor<int, [3]> {\n print 10\n return [0, 2, 4] ↦ tensor<int, [3]>\n}\nmain {\n print reduce via sum from source() let x if x ≻ 0 { return 8 / x }\n}";
    assert_eq!(crate::test_support::run_c(source), "10\n6\n");
}

#[test]
fn bodyless_integer_tensor_folds_use_flat_members() {
    let source = "main {\n let tensor<int, [3]> t ← [2, 3, 4] ↦ tensor<int, [3]>\n print reduce via sum from t\n print reduce via product from t\n}";
    assert_eq!(crate::test_support::run_c(source), "9\n24\n");
}

#[test]
fn filtered_tensor_fold_respects_strided_views() {
    let source = "main {\n let tensor<int, [4]> source ← [2, 100, 4, 200] ↦ tensor<int, [4]>\n let tensor<int, [2]> view ← source.slice(0, 4, 2)\n print reduce via sum from view let x if x ≻ 0 { return x }\n}";
    assert_eq!(crate::test_support::run_c(source), "6\n");
}

#[test]
fn floating_range_folds_keep_f32_width() {
    let source = "main {\n let f32 factor ← 1.5\n let f32 p ← reduce via product inclusive 2 let i { return factor }\n let f32 s ← reduce via sum inclusive 2 let i { return factor }\n let f32 m ← reduce via max inclusive 2 let i { return factor }\n print p\n print s\n print m\n}";
    assert_eq!(crate::test_support::run_c(source), "3.375\n4.5\n1.5\n");
}

#[test]
fn integer_tensor_lockstep_fold_runs() {
    let source = "main {\n let tensor<int, [3]> a ← [1, 2, 3] ↦ tensor<int, [3]>\n let tensor<int, [3]> b ← [4, 5, 6] ↦ tensor<int, [3]>\n print reduce via sum from a with b let x with y { return x * y }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&crate::test_support::program(
            "tensor-lockstep",
            &crate::test_support::inline(source)
        )),
        "32\n"
    );
}

#[test]
fn integer_tensor_lockstep_sources_and_boolean_terms_execute_in_order() {
    let source = r#"
fn left() → tensor<int, [3]> {
 print 1
 return [1, 2, 3] ↦ tensor<int, [3]>
}
fn right() → tensor<int, [3]> {
 print 2
 return [3, 2, 1] ↦ tensor<int, [3]>
}
main {
    print reduce via count from left() with right() let x with y { return x ≻ y }
    let tensor<int, [3]> a ← [1, 2, 3] ↦ tensor<int, [3]>
    let tensor<int, [3]> b ← [3, 2, 1] ↦ tensor<int, [3]>
    print reduce via sum from a with b let x with y if y ≻ 1 { return x + y }
    let list<int> none ← []
    let tensor<int, [0]> blank ← none ↦ tensor<int, [0]>
    print reduce via sum from blank with blank let x with y { return x + y }
}
"#;
    let code = crate::test_support::program("lockstep-order", &crate::test_support::inline(source));
    assert_eq!(crate::test_support::run_c_code(&code), "1\n2\n1\n8\n0\n");
}

#[test]
fn tensor_lockstep_unknown_extents_fail_closed() {
    let source = "fn total(tensor<int, [_]> a, tensor<int, [_]> b) → int { return reduce via sum from a with b let x with y { return x + y } }\nmain {}";
    let result =
        crate::test_support::compile_c("unknown-extents", &crate::test_support::inline(source));
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == Some("E1015"))
    );
}

#[test]
fn integer_tensor_lockstep_empty_rank_two_has_no_coordinate_division() {
    let source = r#"
main {
    let list<int> none ← []
    let tensor<int, [2, 0]> a ← none ↦ tensor<int, [2, 0]>
    let tensor<int, [2, 0]> b ← none ↦ tensor<int, [2, 0]>
    print reduce via sum from a with b at [i, j] let x with y { return i + j + x + y }
}
"#;
    let code = crate::test_support::program("empty-rank-two", &crate::test_support::inline(source));
    assert_eq!(crate::test_support::run_c_code(&code), "0\n");
}

#[test]
fn tensor_lockstep_different_shapes_with_equal_lengths_are_rejected() {
    let source = r#"
fn total(tensor<int, [2, 3]> a, tensor<int, [3, 2]> b) → int {
    return reduce via sum from a with b let x with y { return x + y }
}
main {}
"#;
    let result =
        crate::test_support::compile_c("unequal-shapes", &crate::test_support::inline(source));
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == Some("E1015")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn tensor_lockstep_symbolic_equal_extents_are_refused_by_c() {
    let source = r#"
fn total<size N>(tensor<int, [N]> a, tensor<int, [N]> b) → int {
    return reduce via sum from a with b let x with y { return x + y }
}
main {}
"#;
    assert_eq!(
        crate::test_support::rejected(source),
        "tensor lockstep reduction without known equal extents"
    );
}

#[test]
fn floating_tensor_first_visits_all_terms_and_returns_the_first_element() {
    let source = r#"
main {
    let tensor<f32, [3]> values ← [1.0, 5.0, 3.0] ↦ tensor<f32, [3]>
    print reduce via first from values let x { return x ≻ 2.0 }
    let tensor<f32, [0]> blank ← tf32[0] {}
    print reduce via first from blank let x { return x ≻ 0.0 }
}
"#;
    let code = crate::test_support::program("first-float", &crate::test_support::inline(source));
    assert_eq!(crate::test_support::run_c_code(&code), "5.0\nnone\n");
    let failure = crate::test_support::run_c_failure(
        "main { let tensor<f32, [3]> v ← [1.0, 5.0, 3.0] ↦ tensor<f32, [3]>\n print reduce via first from v at [i] let x { return 1 / (1 - i) ≻ 0 } }",
    );
    assert!(failure.contains("integer division failed"), "{failure}");
}

#[test]
fn floating_tensor_first_f64_honors_filter_and_no_match() {
    let source = r#"
main {
    let tensor<f64, [3]> v ← [1.25, 2.5, 3.75] ↦ tensor<f64, [3]>
    print reduce via first from v at [i] let x if i ≻ 0 { return x ≻ 0.0 }
    print reduce via first from v let x { return x ≻ 9.0 }
}
"#;
    let code = crate::test_support::program("first-f64", &crate::test_support::inline(source));
    assert_eq!(crate::test_support::run_c_code(&code), "2.5\nnone\n");
}

#[test]
fn thread_ordered_grid_reduction_refuses_by_name() {
    let body = "@ public\nkernel total(tensor<f32, [4]> xs) → f32 { return reduce via sum from xs at [i] thread ordered let x { return x } }\nmain {}";
    let result = crate::test_support::compile_c("ordered.fab", &crate::test_support::inline(body));
    assert!(result.output.is_none());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|d| d.code == Some("E1765"))
        .unwrap_or_else(|| panic!("expected a C emitter refusal: {:?}", result.diagnostics));
    for (name, value) in [
        ("issue", "ordered_thread_reduction_not_yet"),
        ("construct", "ordered thread reduction"),
        ("target", "c"),
    ] {
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == name && arg.value == value),
            "{diagnostic:?}"
        );
    }
}

#[test]
fn dynamic_range_lockstep_reduction_checks_steps_before_lengths() {
    let source = r#"fn fold(int n, int m, int stride) → int {
    return reduce via sum exclusive n with exclusive m with inclusive -1 step stride let a with b with c { return a + b + c }
}
main { }
"#;
    let code = emitted(source);
    let step = code.find("range step must be positive").unwrap();
    let mismatch = code
        .find("iteration sources must have equal length")
        .unwrap();
    assert_eq!(
        code.matches("iteration sources must have equal length")
            .count(),
        2,
        "{code}"
    );
    let walk = code[mismatch..].find("for (").unwrap() + mismatch;
    assert!(step < mismatch && mismatch < walk, "{code}");
}

#[test]
fn dynamic_mixed_range_tensor_reduction_guards_both_orders() {
    for head in ["exclusive n with xs", "from xs with exclusive n"] {
        let source = format!(
            "fn fold(tensor<int, [3]> xs, int n) → int {{ return reduce via sum {head} let a with b {{ return a }} }}\nmain {{ }}"
        );
        let code = emitted(&source);
        let mismatch = code
            .find("iteration sources must have equal length")
            .unwrap();
        let walk = code[mismatch..].find("for (").unwrap() + mismatch;
        assert!(mismatch < walk, "{head}: {code}");
        assert!(code[..mismatch].contains("faber_tensor_"), "{head}: {code}");
    }
}
