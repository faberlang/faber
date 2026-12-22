//! Per-function C arena elision for settled-static functions and methods (`#5718`).
//!
//! Verifies that settled-static callables (both authored `static` and unlabeled same-module
//! inferred `static`) omit `faber_arena *faber_a` from their C prototypes, definitions, and
//! direct call sites, while allocating functions retain it, the function-value ABI stays
//! module-uniform with thunks dropping forwarded `faber_a` for static targets, and imported
//! callables follow their explicit `CImportedFunction::is_static` contract.

use crate::test_support::{emitted, inline, program, run_c, run_c_output_with};
use crate::{CCodegen, CImportedFunction, CImportedParam};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    HirStatement, HirStatementKind,
};
use radix_module::codegen::Target;
use radix_module::driver::{AnalyzeRequest, Config as DriverConfig, Session, analyze_source};
use radix_module::semantic::passes::callable_discipline::{
    settled_static_closures, settled_static_defs,
};
use radix_types::{Primitive, SemanticParamMode, TypeId, TypeTable};

const SANITIZED_FLAGS: &[&str] = &[
    "-Wall",
    "-Wextra",
    "-Wno-unused-const-variable",
    "-Wno-unused-variable",
    "-Werror",
    "-fsanitize=undefined,address",
];

fn run_c_sanitized_code(code: &str) -> String {
    let run = run_c_output_with(code, SANITIZED_FLAGS);
    assert!(
        run.status.success(),
        "sanitized C program failed with {}:\nstderr:\n{}\ncode:\n{code}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).expect("sanitized C stdout is UTF-8")
}

fn run_c_sanitized(source: &str) -> String {
    let code = program("static-arena-elision.fab", &inline(source));
    run_c_sanitized_code(&code)
}

fn run_c_sanitized_with_args(code: &str, args: &[&str]) -> String {
    let directory = std::env::temp_dir().join(format!(
        "radix-hir-c-cli-static-{}-{}",
        std::process::id(),
        args.join("-")
    ));
    std::fs::create_dir_all(&directory).expect("create generated-C cli test directory");
    let source = directory.join("main.c");
    let executable = directory.join("main");
    std::fs::write(&source, code).expect("write generated C source");
    let runtime = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = std::process::Command::new(compiler)
        .arg("-std=gnu11")
        .arg("-pthread")
        .args(SANITIZED_FLAGS)
        .arg("-I")
        .arg(runtime)
        .arg(&source)
        .arg("-lm")
        .arg("-o")
        .arg(&executable)
        .output()
        .expect("compile generated CLI C program");
    assert!(
        build.status.success(),
        "generated CLI C compilation failed:\n{}\ncode:\n{code}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = std::process::Command::new(&executable)
        .args(args)
        .output()
        .expect("run generated CLI C program");
    std::fs::remove_dir_all(&directory).ok();
    assert!(
        run.status.success(),
        "sanitized CLI C program failed with {}:\nstderr:\n{}\ncode:\n{code}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).expect("sanitized CLI C stdout is UTF-8")
}

fn emit_package_entry(source: &str, exported_names: &[&str]) -> String {
    let session = Session::new(
        DriverConfig::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let analyzed = analyze_source(
        &session,
        "pkg-static-elision.fab",
        &inline(source),
        AnalyzeRequest::default(),
    )
    .expect("analyzed module");
    let exported: FxHashSet<String> = exported_names
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    let mut codegen = CCodegen::new(&analyzed.hir, &analyzed.interner);
    codegen.set_display_tokens(analyzed.display_tokens.clone());
    codegen.set_exported_functions(exported);
    codegen.set_static_functions(settled_static_defs(
        &analyzed.hir,
        &analyzed.callable_discipline,
    ));
    codegen.set_static_closures(settled_static_closures(&analyzed.callable_discipline));
    codegen
        .generate_package_unit(&analyzed.hir, &analyzed.types, true)
        .expect("package unit with arena")
        .code
}

#[test]
fn settled_static_and_inferred_functions_elide_arena_beside_allocating_fn() {
    let source = "\
fn scale(i32 x) static → i32 {
    return x * 2
}

fn nudge(i32 x) → i32 {
    return scale(x) + 1
}

fn format_pair(i32 a, i32 b) → string {
    return \"§:§\"(a, b)
}

main {
    let i32 a ← scale(10)
    let i32 b ← nudge(10)
    print format_pair(a, b)
}";
    let code = emitted(source);

    // Module uses an arena because `format_pair` allocates via `faber_join`.
    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");

    // Authored `static` fn omits `faber_arena *` in prototype and definition.
    assert!(code.contains("static int32_t f_scale(int32_t);"), "{code}");
    assert!(
        code.contains("static int32_t f_scale(int32_t p_x) {"),
        "{code}"
    );
    assert!(!code.contains("f_scale(faber_arena"), "{code}");
    assert!(!code.contains("f_scale(faber_a"), "{code}");

    // Unlabeled same-module fn inferred `static` omits `faber_arena *` as well.
    assert!(code.contains("static int32_t f_nudge(int32_t);"), "{code}");
    assert!(
        code.contains("static int32_t f_nudge(int32_t p_x) {"),
        "{code}"
    );
    assert!(!code.contains("f_nudge(faber_arena"), "{code}");
    assert!(!code.contains("f_nudge(faber_a"), "{code}");

    // Direct call sites pass no `faber_a`.
    assert!(
        code.contains("f_scale(((int64_t)faber_store_i32(((int64_t)p_x)"),
        "{code}"
    );
    assert!(code.contains("f_scale(INT64_C(10))"), "{code}");
    assert!(code.contains("f_nudge(INT64_C(10))"), "{code}");

    // Allocating fn beside them retains `faber_arena *` and receives `faber_a`.
    assert!(
        code.contains("static const char *f_format_pair(faber_arena *, int32_t, int32_t);"),
        "{code}"
    );
    assert!(
        code.contains(
            "static const char *f_format_pair(faber_arena *faber_a, int32_t p_a, int32_t p_b) {"
        ),
        "{code}"
    );
    assert!(code.contains("f_format_pair(faber_a,"), "{code}");

    assert_eq!(run_c(source), "20:21\n");
}

#[test]
fn static_function_as_value_uses_uniform_thunk_without_forwarding_arena() {
    let source = "\
fn scale(i32 x) static → i32 {
    return x * 3
}

fn plus_one(i32 x) → i32 {
    return x + 1
}

fn format_with((i32) → i32 cb, i32 x) → string {
    return \"val=§\"(cb(x))
}

fn apply_static((i32) static → i32 cb, i32 x) static → i32 {
    return cb(x)
}

main {
    print format_with(scale, 7)
    print format_with(plus_one, 7)
    print apply_static(scale, 5)
}";
    let code = emitted(source);

    // Direct definitions omit `faber_arena *`.
    assert!(
        code.contains("static int32_t f_scale(int32_t p_x) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_plus_one(int32_t p_x) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_apply_static(faber_fn p_cb, int32_t p_x) {"),
        "{code}"
    );

    // Value-ABI thunks keep the uniform `faber_arena *faber_a` parameter, discard it,
    // and call the settled-static targets without forwarding `faber_a`.
    assert!(
        code.contains(
            "static int32_t f_thunk_f_scale(faber_arena *faber_a, void *faber_env, int32_t a0) {\n    (void)faber_a;\n    (void)faber_env;\n    return f_scale(a0);\n}"
        ),
        "{code}"
    );
    assert!(
        code.contains(
            "static int32_t f_thunk_f_plus_one(faber_arena *faber_a, void *faber_env, int32_t a0) {\n    (void)faber_a;\n    (void)faber_env;\n    return f_plus_one(a0);\n}"
        ),
        "{code}"
    );

    // Function-value pointer cast keeps the uniform `(faber_arena *, void *, ...)` signature;
    // the allocating caller passes `faber_a`, while the static caller passes `NULL`.
    assert!(
        code.contains(
            "((int32_t (*)(faber_arena *, void *, int32_t))p_cb.code)(faber_a, p_cb.env,"
        ),
        "{code}"
    );
    assert!(
        code.contains("((int32_t (*)(faber_arena *, void *, int32_t))p_cb.code)(NULL, p_cb.env,"),
        "{code}"
    );

    assert_eq!(run_c(source), "val=21\nval=8\n15\n");
}

#[test]
fn recursive_settled_static_functions_elide_arena() {
    let source = "\
fn fact(i32 n) static → i32 {
    if n ≼ 1 {
        return 1
    }
    let i32 prev ← n - 1
    return n * fact(prev)
}

fn sum_down(i32 n) → i32 {
    if n ≼ 0 {
        return 0
    }
    let i32 prev ← n - 1
    return n + sum_down(prev)
}

fn label(i32 a, i32 b) → string {
    return \"§/§\"(a, b)
}

main {
    print label(fact(5), sum_down(5))
}";
    let code = emitted(source);

    assert!(code.contains("static int32_t f_fact(int32_t);"), "{code}");
    assert!(
        code.contains("static int32_t f_fact(int32_t p_n) {"),
        "{code}"
    );
    assert!(!code.contains("f_fact(faber_a"), "{code}");

    assert!(
        code.contains("static int32_t f_sum_down(int32_t);"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_sum_down(int32_t p_n) {"),
        "{code}"
    );
    assert!(!code.contains("f_sum_down(faber_a"), "{code}");

    assert!(
        code.contains(
            "static const char *f_label(faber_arena *faber_a, int32_t p_a, int32_t p_b) {"
        ),
        "{code}"
    );

    assert_eq!(run_c(source), "120/15\n");
}

#[test]
fn static_methods_creo_hook_and_non_escaping_class_all_elide_arena() {
    let source = "\
class Counter {
    mut i32 value

    fn creo() {
        self.value ← self.value + 1
    }

    fn bump(i32 delta) static → i32 {
        self.value ← self.value + delta
        return self.value
    }

    fn read() → i32 {
        return self.value
    }
}

fn count_from(mut Counter c, i32 delta) static → i32 {
    let i32 bumped ← c.bump(delta)
    if bumped ≻ 0 {
        return c.read()
    }
    return bumped
}

fn label(i32 x) → string {
    return \"v=§\"(x)
}

main {
    mut Counter c ← Counter { value ← 10 }
    mut Counter c2 ← Counter { value ← 10 }
    print c.bump(4)
    print label(count_from(mut c2, 4))
}";
    let code = emitted(source);

    // Module uses an arena because `label` allocates, while `creo`, `bump`, `read`,
    // and `count_from` all settle `static` and elide `faber_arena *` without heap allocation.
    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");
    assert!(
        code.contains("static void g_Counter_creo(g_Counter *faber_self) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t g_Counter_bump(g_Counter *faber_self, int32_t p_delta) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t g_Counter_read(g_Counter *faber_self) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_count_from(g_Counter *p_c, int32_t p_delta) {"),
        "{code}"
    );
    assert!(!code.contains("g_Counter_creo(faber_a"), "{code}");
    assert!(!code.contains("g_Counter_bump(faber_a"), "{code}");
    assert!(!code.contains("g_Counter_read(faber_a"), "{code}");
    assert!(!code.contains("f_count_from(faber_a"), "{code}");
    assert!(!code.contains("faber_static_alloc"), "{code}");

    assert_eq!(run_c_sanitized(source), "15\nv=15\n");
}

#[test]
fn unmarked_public_export_inferred_static_uses_static_entry_and_stays_safe_under_null_arena() {
    let source = "\
@ public
fn exported_unmarked(i32 x) → i32 {
    let i32 scaled ← x * 3
    return scaled + 1
}

fn apply_any((i32) → i32 cb, i32 x) → i32 {
    return cb(x)
}

fn apply_static((i32) static → i32 cb, i32 x) static → i32 {
    return cb(x)
}

fn call_direct(i32 x) static → i32 {
    return exported_unmarked(x)
}

fn tag(i32 n) → string {
    return \"r=§\"(n)
}

main {
    let (i32) static → i32 wrapped ← i32 x static → i32 ∴ exported_unmarked(x)
    print tag(call_direct(4))
    print apply_any(exported_unmarked, 5)
    print apply_static(wrapped, 6)
}";
    let code = emit_package_entry(source, &["exported_unmarked"]);

    // External exported symbol keeps `faber_arena *faber_a` for cross-module ABI,
    // discards it, and forwards to the internal arena-elided `f_exported_unmarked_static`.
    assert!(
        code.contains("static int32_t f_exported_unmarked_static(int32_t p_x) {"),
        "{code}"
    );
    assert!(
        code.contains(
            "int32_t f_exported_unmarked(faber_arena *faber_a, int32_t p_x) {\n    (void)faber_a;\n    return f_exported_unmarked_static(p_x);\n}"
        ),
        "{code}"
    );
    // Same-module direct calls and value-ABI thunk target the internal static entry.
    assert!(
        code.contains(
            "static int32_t f_thunk_f_exported_unmarked_static(faber_arena *faber_a, void *faber_env, int32_t a0) {\n    (void)faber_a;\n    (void)faber_env;\n    return f_exported_unmarked_static(a0);\n}"
        ),
        "{code}"
    );
    assert!(code.contains("f_exported_unmarked_static("), "{code}");
    assert!(!code.contains("f_exported_unmarked(faber_a,"), "{code}");

    assert_eq!(run_c_sanitized_code(&code), "r=13\n16\n19\n");
}

#[test]
fn authored_static_exports_and_internal_static_fns_lower_values_without_heap_or_arena() {
    let source = "\
union Shape {
    Unit,
    Box {
        i32 w
        i32 h
    }
}

@ public
fn static_matrix_export(f64 a) static → f64 {
    let matrix<f64, [2, 2]> m ← [[a, 0.0], [0.0, 2.0]] ↦ matrix<f64, [2, 2]>
    let matrix<f64, [2, 2]> mt ← m.transpose()
    let matrix<f64, [2, 2]> prod ← m ⋅ mt
    let matrix<f64, [2, 2]> ∪ none inv ← prod.invert()
    let matrix<f64, [2, 2]> ok ← inv coalesce m
    return ok[[0, 0]] + ok[[1, 1]]
}

@ public
fn static_point_sum_export(i32 x) static → i32 {
    let record<x: i32, y: i32> base ← record<x: i32, y: i32> { x = x, y = x + 1 }
    let record<x: i32, y: i32> dup ← base
    return dup.x + dup.y
}

@ public
fn static_bounded_list_len_export(i32 x) static → i32 {
    mut list<i32, size 4> xs ← [x, x + 1]
    do { xs.append(x + 2) } catch err { print err }
    let list<i32, size 4> dup ← copy xs
    return dup.length() ↦ i32 ⊥ 0
}

fn static_print_and_shape(string word, i32 x) static → i32 {
    let record<x: i32, y: i32> base ← record<x: i32, y: i32> { x = x, y = x + 1 }
    let record<x: i32, y: i32> p ← base
    let Shape s ← variant Box { w = p.x, h = p.y } ∷ Shape
    mut list<i32, size 4> xs ← [x, x + 1]
    do { xs.append(x + 2) } catch err { print err }
    let list<i32, size 4> dup ← copy xs
    print word[0]
    print word.get(0)
    print word.get(9)
    print dup
    print p.x
    print s
    return dup.length() ↦ i32 ⊥ 0
}

fn apply_static((string, i32) static → i32 cb, string word, i32 x) static → i32 {
    return cb(word, x)
}

fn alloc_tag(i32 n) → string {
    return \"ok=§\"(n)
}

main {
    print static_matrix_export(2.0)
    print static_point_sum_export(3)
    print static_bounded_list_len_export(3)
    print alloc_tag(apply_static(static_print_and_shape, \"hi\", 3))
}";
    let code = emit_package_entry(
        source,
        &[
            "static_matrix_export",
            "static_point_sum_export",
            "static_bounded_list_len_export",
        ],
    );

    // Module has an arena because `alloc_tag` allocates.
    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");

    // Every authored static export and internal static fn elides `faber_arena *`.
    assert!(
        code.contains("double f_static_matrix_export(double p_a) {"),
        "{code}"
    );
    assert!(
        code.contains("int32_t f_static_point_sum_export(int32_t p_x) {"),
        "{code}"
    );
    assert!(
        code.contains("int32_t f_static_bounded_list_len_export(int32_t p_x) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_static_print_and_shape(const char *p_word, int32_t p_x) {"),
        "{code}"
    );
    // Stack/value lowering emits zero arena allocations and zero malloc/static heap helpers.
    assert!(!code.contains("f_static_matrix_export(faber_a"), "{code}");
    assert!(
        !code.contains("f_static_point_sum_export(faber_a"),
        "{code}"
    );
    assert!(
        !code.contains("f_static_bounded_list_len_export(faber_a"),
        "{code}"
    );
    assert!(
        !code.contains("f_static_print_and_shape(faber_a,"),
        "{code}"
    );
    assert!(!code.contains("faber_alloc("), "{code}");
    assert!(!code.contains("faber_static_alloc"), "{code}");
    assert!(!code.contains("malloc("), "{code}");

    let output = run_c_sanitized_code(&code);
    assert_eq!(
        output,
        "0.5\n7\n3\nh\nh\nnone\n[3, 4, 5]\n3\nShape.Box { w = 3, h = 4 }\nok=3\n"
    );
}

#[test]
fn static_functions_returning_class_union_and_bounded_list_use_sret_without_arena() {
    let source = "\
union Shape {
    Unit,
    Box {
        i32 w
        i32 h
    }
}

union Wrapper {
    Wrap {
        Shape origin
        list<i32, size 4> items
    }
}

@ public
fn static_shape_export(i32 w, i32 h) static → Shape {
    if w ≼ 0 {
        return variant Unit ∷ Shape
    }
    return variant Box { w = w, h = h } ∷ Shape
}

@ public
fn static_bounded_list_export(i32 x) static → list<i32, size 4> {
    mut list<i32, size 4> xs ← [x, x + 1]
    do { xs.append(x + 2) } catch err { print err }
    let list<i32, size 4> dup ← copy xs
    return dup
}

@ public
fn static_wrapper_export(i32 x) static → Wrapper {
    let Shape s ← static_shape_export(x, x + 1)
    let Wrapper w ← variant Wrap { origin = s, items = static_bounded_list_export(x) } ∷ Wrapper
    let Wrapper dup ← copy w
    return dup
}

fn static_chain_consumer(i32 x) static → i32 {
    let Shape s ← static_shape_export(x, x + 1)
    let Shape u ← static_shape_export(0, 0)
    let list<i32, size 4> xs ← static_bounded_list_export(x)
    let Wrapper w ← static_wrapper_export(x + 1)
    print s
    print u
    print xs
    match w {
        case Wrap let origin, items {
            print origin
            print items
            return items.length() ↦ i32 ⊥ 0
        }
    }
}

fn alloc_tag(i32 n) → string {
    return \"sum=§\"(n)
}

main {
    let Shape direct_s ← static_shape_export(10, 11)
    let list<i32, size 4> direct_xs ← static_bounded_list_export(7)
    print direct_s
    print direct_xs
    print alloc_tag(static_chain_consumer(3))
}";
    let code = emit_package_entry(
        source,
        &[
            "static_shape_export",
            "static_bounded_list_export",
            "static_wrapper_export",
        ],
    );

    // Module has an arena because `alloc_tag` allocates.
    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");

    // Every authored static export returning a pointer-backed aggregate takes caller-owned
    // `faber_sret` instead of `faber_arena *`, with zero `malloc` or `faber_static_alloc`.
    assert!(
        code.contains(
            "g_Shape *f_static_shape_export(g_Shape *faber_sret, int32_t p_w, int32_t p_h) {"
        ),
        "{code}"
    );
    assert!(
        code.contains(
            "faber_list_i32 *f_static_bounded_list_export(faber_sret_list_i32_4 *faber_sret, int32_t p_x) {"
        ),
        "{code}"
    );
    assert!(
        code.contains(
            "g_Wrapper *f_static_wrapper_export(faber_sret_g_Wrapper *faber_sret, int32_t p_x) {"
        ),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_static_chain_consumer(int32_t p_x) {"),
        "{code}"
    );
    assert!(!code.contains("f_static_shape_export(faber_a,"), "{code}");
    assert!(
        !code.contains("f_static_shape_export(faber_arena"),
        "{code}"
    );
    assert!(
        !code.contains("f_static_bounded_list_export(faber_a,"),
        "{code}"
    );
    assert!(
        !code.contains("f_static_bounded_list_export(faber_arena"),
        "{code}"
    );
    assert!(!code.contains("f_static_wrapper_export(faber_a,"), "{code}");
    assert!(
        !code.contains("f_static_wrapper_export(faber_arena"),
        "{code}"
    );
    assert!(!code.contains("faber_static_alloc"), "{code}");
    assert!(!code.contains("malloc("), "{code}");

    assert_eq!(
        run_c_sanitized_code(&code),
        "Shape.Box { w = 10, h = 11 }\n[7, 8, 9]\nShape.Box { w = 3, h = 4 }\nShape.Unit\n[3, 4, 5]\nShape.Box { w = 4, h = 5 }\n[4, 5, 6]\nsum=3\n"
    );
}

#[test]
fn static_function_returning_class_as_value_and_mut_params_work_under_asan() {
    let source = "\
class Point {
    mut i32 x
    let i32 y
}

union Pair {
    Pt {
        i32 x
        i32 y
    }
}

@ public
fn make_pair(i32 x) static → Pair {
    return variant Pt { x = x, y = x + 1 } ∷ Pair
}

fn shift_point(mut Point p, i32 dx) static {
    p.x ← p.x + dx
}

fn push_bounded(mut list<i32, size 4> xs, i32 v) static {
    do { xs.append(v) } catch err { print err }
}

fn call_any((i32) → Pair cb, i32 x) → i32 {
    let Pair p ← cb(x)
    match p {
        case Pt let a, b {
            return a + b
        }
    }
}

fn call_static((i32) static → Pair cb, mut Point pt, i32 x) static → i32 {
    let Pair p ← cb(x)
    shift_point(mut pt, 10)
    mut list<i32, size 4> xs ← [pt.x]
    mut i32 py ← 0
    match p {
        case Pt let a, b {
            py ← b + (a - a)
        }
    }
    push_bounded(mut xs, py)
    print xs
    return pt.x + py
}

fn alloc_banner(i32 a, i32 b) → string {
    return \"§/§\"(a, b)
}

main {
    let (i32) static → Pair mk ← i32 x static → Pair ∴ variant Pt { x = x, y = x + 5 } ∷ Pair
    mut Point p1 ← Point { x ← 4, y ← 5 }
    mut Point p2 ← Point { x ← 5, y ← 10 }
    print alloc_banner(call_any(make_pair, 3), call_static(make_pair, mut p1, 4))
    print alloc_banner(call_any(mk, 2), call_static(mk, mut p2, 5))
}";
    let code = emit_package_entry(source, &["make_pair"]);

    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");
    assert!(
        code.contains("g_Pair *f_make_pair(g_Pair *faber_sret, int32_t p_x) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_call_static(faber_fn p_cb, g_Point *p_pt, int32_t p_x) {"),
        "{code}"
    );
    assert!(code.contains("faber_stack_arena_init("), "{code}");
    assert!(!code.contains("faber_static_alloc"), "{code}");
    assert!(!code.contains("malloc("), "{code}");

    assert_eq!(
        run_c_sanitized_code(&code),
        "[14, 5]\n7/19\n[15, 10]\n9/25\n"
    );
}

#[test]
fn catchable_tensor_shape_mismatch_in_static_body_preserves_extents() {
    let source = "\
fn same_rows<size N>(ref tf32[size N, 2] left, ref tf32[size N, 2] right) static → int {
    if right.length() ≻ 0 {
        return left.length()
    }
    return 0
}

fn check_static<size N, size M>(ref tf32[size N, 2] left, ref tf32[size M, 2] right) static → int ⇥ string {
    return same_rows(left, right)
}

fn runtime_extent(int value) → int {
    return value
}

fn alloc_tag(int n) → string {
    return \"done=§\"(n)
}

main {
    let int n ← runtime_extent(2)
    let int m ← runtime_extent(3)
    let list<f32> flat_left ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> flat_right ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[size n, 2] left ← flat_left ↦ tensor<f32, [size n, 2]>
    let tf32[size m, 2] right ← flat_right ↦ tensor<f32, [size m, 2]>
    do {
        print alloc_tag(check_static(left, right))
    }
    catch err {
        print err
    }
    print alloc_tag(check_static(left, left))
}";
    let code = program("static-tensor-shape-mismatch.fab", &inline(source));

    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");
    assert!(code.contains("_Thread_local"), "{code}");
    assert!(
        code.contains("tensor runtime shape mismatch: %\" PRId64 \" != %\" PRId64"),
        "{code}"
    );

    assert_eq!(
        run_c_sanitized_code(&code),
        "tensor runtime shape mismatch: 2 != 3\ndone=4\n"
    );
}

#[test]
fn static_function_returning_pointer_backed_record_uses_sret_without_arena() {
    let source = "\
fn make_bounded_items(i32 x) static → list<i32, size 4> {
    mut list<i32, size 4> xs ← [x, x + 1]
    do { xs.append(x + 2) } catch err { print err }
    return xs
}

@ public
fn make_record(i32 x) static → record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int> {
    let record<x: i32, y: i32> p ← record<x: i32, y: i32> { x = x, y = x + 10 }
    return record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int> {
        origin = p,
        items = make_bounded_items(x),
        tag = x * 2
    }
}

fn make_nested(i32 x) static → record<inner: record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int>, flag: bool> {
    let record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int> base ← make_record(x)
    print base.origin.x
    let record<x: i32, y: i32> p ← record<x: i32, y: i32> { x = base.origin.x + 100, y = base.origin.y }
    let record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int> updated ← record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int> {
        origin = p,
        items = make_bounded_items(x),
        tag = base.tag
    }
    return record<inner: record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int>, flag: bool> {
        inner = updated,
        flag = true
    }
}

fn consume_record_static(i32 x) static → i32 {
    let record<inner: record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int>, flag: bool> n ← make_nested(x)
    print n.inner.origin.x
    print n.inner.items
    let i32 t ← n.inner.tag ↦ i32 ⊥ 0
    return n.inner.origin.x + t
}

fn alloc_tag(i32 n) → string {
    return \"rec=§\"(n)
}

main {
    let record<origin: record<x: i32, y: i32>, items: list<i32, size 4>, tag: int> direct ← make_record(4)
    print direct.origin.x
    print direct.items
    print alloc_tag(consume_record_static(3))
}";
    let code = emit_package_entry(source, &["make_record"]);

    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");
    assert!(code.contains("typedef struct faber_sret_record_"), "{code}");
    assert!(code.contains("faber_sret_store_record_"), "{code}");
    assert!(!code.contains("f_make_record(faber_arena"), "{code}");
    assert!(!code.contains("f_make_record(faber_a,"), "{code}");
    assert!(!code.contains("f_make_nested(faber_arena"), "{code}");
    assert!(
        !code.contains("f_consume_record_static(faber_arena"),
        "{code}"
    );
    assert!(!code.contains("faber_static_alloc"), "{code}");
    assert!(!code.contains("malloc("), "{code}");

    assert_eq!(
        run_c_sanitized_code(&code),
        "4\n[4, 5, 6]\n3\n103\n[3, 4, 5]\nrec=109\n"
    );
}

#[test]
fn static_cli_command_callback_elides_arena_and_runs_safely_from_static_caller() {
    let source = "\
@ command { name = \"ping\" }
fn ping() static → void {
    let record<n: i32> c ← record<n: i32> { n = 7 }
    print c.n
}

fn invoke_static(() static → void cb) static → void {
    cb()
}

@ command { name = \"run\" }
fn run_cmd() → void {
    invoke_static(ping)
}

@ cli { name = \"static-cli-cb\" }
main args args {}";
    let code = program("static-cli-callback.fab", &inline(source));

    assert!(code.contains("static void f_ping_static(void) {"), "{code}");
    assert!(
        code.contains(
            "f_ping(faber_arena *faber_a) {\n    (void)faber_a;\n    f_ping_static();\n}"
        ),
        "{code}"
    );
    assert!(
        code.contains(
            "static void f_thunk_f_ping_static(faber_arena *faber_a, void *faber_env) {\n    (void)faber_a;\n    (void)faber_env;\n    f_ping_static();\n}"
        ),
        "{code}"
    );
    assert!(code.contains("f_ping(faber_a);"), "{code}");
    assert!(!code.contains("faber_static_alloc"), "{code}");
    assert!(!code.contains("malloc("), "{code}");

    assert_eq!(run_c_sanitized_with_args(&code, &["ping"]), "7\n");
    assert_eq!(run_c_sanitized_with_args(&code, &["run"]), "7\n");
}

#[test]
fn static_export_passing_multiple_classes_and_branch_construction_elides_arena() {
    let source = "\
class Point {
    let i32 x
    let i32 y

    fn sum_with(Point other) static → i32 {
        return self.x + other.x + self.y + other.y
    }
}

union Pair {
    Pt {
        i32 x
        i32 y
    }
}

fn combine(Point a, Point b) static → i32 {
    return a.x * b.y + a.y * b.x
}

@ public
fn build_combined(bool flag, Point p1, Point p2) static → Pair {
    let i32 cross ← combine(p1, p2)
    let i32 total ← p1.sum_with(p2)
    mut Pair out ← variant Pt { x = 0, y = 0 } ∷ Pair
    if flag {
        out ← variant Pt { x = cross, y = total } ∷ Pair
    } else {
        out ← variant Pt { x = total, y = cross } ∷ Pair
    }
    return out
}

fn call_static_build(bool flag, Point p1, Point p2) static → i32 {
    let Pair p ← build_combined(flag, p1, p2)
    print p
    match p {
        case Pt let a, b {
            return a + b
        }
    }
}

fn alloc_tag(i32 n) → string {
    return \"comb=§\"(n)
}

main {
    let Point p1 ← Point { x ← 2, y ← 3 }
    let Point p2 ← Point { x ← 4, y ← 5 }
    let Pair direct ← build_combined(true, p1, p2)
    print direct
    print alloc_tag(call_static_build(false, p1, p2))
}";
    let code = emit_package_entry(source, &["build_combined"]);

    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");
    assert!(
        code.contains("g_Pair *f_build_combined(g_Pair *faber_sret, bool p_flag, g_Point *p_p1, g_Point *p_p2) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t f_combine(g_Point *p_a, g_Point *p_b) {"),
        "{code}"
    );
    assert!(
        code.contains("static int32_t g_Point_sum_with(g_Point *faber_self, g_Point *p_other) {"),
        "{code}"
    );
    assert!(!code.contains("f_build_combined(faber_arena"), "{code}");
    assert!(!code.contains("f_build_combined(faber_a,"), "{code}");
    assert!(!code.contains("faber_static_alloc"), "{code}");
    assert!(!code.contains("malloc("), "{code}");

    // p1 = (2, 3), p2 = (4, 5) => cross = 2*5 + 3*4 = 22, total = 2+4+3+5 = 14
    assert_eq!(
        run_c_sanitized_code(&code),
        "Pair.Pt { x = 22, y = 14 }\nPair.Pt { x = 14, y = 22 }\ncomb=36\n"
    );
}

#[test]
fn static_and_inferred_static_closures_ignore_null_arena_in_indirect_calls() {
    let source = "\
fn apply_static((i32) static → i32 cb, i32 x) static → i32 {
    return cb(x)
}

fn apply_any((i32) → i32 cb, i32 x) → i32 {
    return cb(x)
}

fn alloc_banner(i32 a, i32 b) → string {
    return \"§,§\"(a, b)
}

main {
    let (i32) static → i32 authored ← i32 x static → i32 ∴ do {
        let record<v: i32> b ← record<v: i32> { v = x * 2 }
        let matrix<f64, [2, 2]> m ← [[1.0, 0.0], [0.0, 1.0]] ↦ matrix<f64, [2, 2]>
        return b.v + (m.length() ↦ i32 ⊥ 0)
    }
    let (i32) → i32 inferred ← i32 x → i32 ∴ do {
        let record<v: i32> b ← record<v: i32> { v = x + 10 }
        return b.v
    }
    print alloc_banner(apply_static(authored, 3), apply_any(inferred, 5))
}";
    let code = emitted(source);

    // Module has an arena, `apply_static` elides it and supplies `NULL` on the indirect call,
    // and both closures compile without touching `faber_a`.
    assert!(code.contains("faber_arena faber_root = {0};"), "{code}");
    assert!(
        code.contains("((int32_t (*)(faber_arena *, void *, int32_t))p_cb.code)(NULL, p_cb.env,"),
        "{code}"
    );
    assert!(!code.contains("faber_alloc(faber_a, sizeof"), "{code}");

    assert_eq!(run_c_sanitized(source), "10,15\n");
}

#[test]
fn imported_static_and_non_static_functions_follow_imported_flag() {
    let mut interner = radix_lexer::Interner::new();
    let binding = DefId(7);
    let fast_sym = interner.intern("fast");
    let slow_sym = interner.intern("slow");
    let span = radix_diagnostics::Span::new(0, 2);

    let make_call = |id: u32, recv_id: u32, arg_id: u32, method| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(id + 10),
            kind: HirExpressionKind::MethodCall(
                Box::new(HirExpression {
                    id: HirId(recv_id),
                    kind: HirExpressionKind::Path(binding),
                    ty: None,
                    span,
                }),
                method,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: HirExpression {
                        id: HirId(arg_id),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(21)),
                        ty: None,
                        span,
                    },
                    span,
                }],
                None,
            ),
            ty: None,
            span,
        }),
        span,
    };

    let module = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                make_call(1, 20, 30, fast_sym),
                make_call(2, 21, 31, slow_sym),
            ],
            None,
            span,
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut types = TypeTable::default();
    let numerus: TypeId = types.intern(radix_types::Type::Primitive(Primitive::Int));
    let param = || CImportedParam {
        ty: numerus,
        mode: SemanticParamMode::Owned,
        optional: false,
    };

    let mut facts = FxHashMap::default();
    facts.insert(
        (binding, fast_sym),
        CImportedFunction {
            c_name: "f_fast".to_owned(),
            params: vec![param()],
            ret: Some(numerus),
            err: None,
            is_static: true,
            unsupported_reason: None,
        },
    );
    facts.insert(
        (binding, slow_sym),
        CImportedFunction {
            c_name: "f_slow".to_owned(),
            params: vec![param()],
            ret: Some(numerus),
            err: None,
            is_static: false,
            unsupported_reason: None,
        },
    );

    let mut emitter = CCodegen::new(&module, &interner);
    emitter.set_imported_functions(facts);
    let code = emitter
        .generate_package_unit(&module, &types, true)
        .expect("package unit with arena")
        .code;

    assert!(code.contains("int64_t f_fast(int64_t);\n"), "{code}");
    assert!(code.contains("f_fast(INT64_C(21));"), "{code}");
    assert!(!code.contains("f_fast(faber_a"), "{code}");

    assert!(
        code.contains("int64_t f_slow(faber_arena *, int64_t);\n"),
        "{code}"
    );
    assert!(code.contains("f_slow(faber_a, INT64_C(21));"), "{code}");
}

#[test]
fn static_function_and_method_returning_an_unbounded_list_keep_arena_elision() {
    // An unbounded list is a shared pointer carrier, like text: an arena-elided
    // static body returns the pointer it was given instead of copying into
    // caller-owned out-storage, so such a return does not force the arena back
    // onto the callable. `wrap` is unmarked and only returns its parameter, so
    // the discipline report settles it static; `Head::first` is the method
    // neighbour of the same shape.
    let source = "\
class Head {
    let list<int> items

    fn first() → list<int> {
        return self.items
    }
}

fn wrap(list<int> v) → list<int> ∪ none {
    return v
}

fn forward(list<int> v) → list<int> ∪ none {
    return wrap(v)
}

fn greeting() → string ∪ none {
    return \"hello\"
}

main {
    let list<int> base ← [1, 2]
    mut list<int> ∪ none xs ← wrap(base)
    xs!append(3)
    xs!append(4)
    print xs!length()
    let string ∪ none text ← greeting()
    print text!length()
    print xs![2]
    let Head h ← Head { items = [7, 8] }
    print h.first().length()
    print forward(base)!length()
}";
    let code = emitted(source);

    // `wrap` keeps the arena elided: no `faber_arena *` in prototype or definition.
    assert!(
        code.contains("static faber_list_i64 *f_wrap(faber_list_i64 *p_v) {"),
        "{code}"
    );
    assert!(!code.contains("f_wrap(faber_arena"), "{code}");
    assert!(!code.contains("f_wrap(faber_a"), "{code}");

    // The method neighbour of the same return shape also elides the arena.
    assert!(
        code.contains("static faber_list_i64 *g_Head_first(g_Head *faber_self) {"),
        "{code}"
    );
    assert!(!code.contains("g_Head_first(faber_arena"), "{code}");
    assert!(!code.contains("g_Head_first(faber_a"), "{code}");

    // A second settled-static caller forwards no arena into the elided callee.
    assert!(
        code.contains("static faber_list_i64 *f_forward(faber_list_i64 *p_v) {"),
        "{code}"
    );
    assert!(!code.contains("f_forward(faber_arena"), "{code}");
    assert!(code.contains("f_forward(l_base)"), "{code}");
    assert!(code.contains("return f_wrap(p_v);"), "{code}");

    assert_eq!(run_c_sanitized(source), "4\n5\n3\n2\n4\n");
}

/// The shipped regression corpus case drives the whole C pipeline and prints
/// exactly the stdout its corpus oracle declares: `wrap` and `greeting` return
/// unbounded carriers from arena-elided settled-static bodies, so `wrap` keeps
/// its `faber_arena *`-free prototype and the `!.` calls run. This pins the
/// repository's own case file (not an embedded copy), the file the edge-c
/// corpus route compiles, so a return-layout or elision regression that refuses
/// it with `E1765` fails here first.
#[test]
fn non_null_method_call_reference_case_prints_its_declared_stdout_on_c() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/operator-group/bang-dot/non-null-method-call.fab");
    let source = std::fs::read_to_string(&path).expect("the corpus case is in the repository");
    let (_, body_and_oracle) = source
        .split_once("+++ faber\n")
        .expect("the corpus case has a Faber source section");
    let (body, oracle) = body_and_oracle
        .split_once("\n+++ text stdout\n")
        .expect("the corpus case declares its stdout");

    // The elided static prototype survives on the case as shipped.
    let code = program("non-null-method-call.fab", &inline(body));
    assert!(
        code.contains("static faber_list_i64 *f_wrap(faber_list_i64 *p_v) {"),
        "{code}"
    );
    assert!(!code.contains("f_wrap(faber_a"), "{code}");

    assert_eq!(run_c_sanitized(&body), oracle);
}

/// A static function returning a scalar-field class is a flat (non-nested) sret
/// return: it pushes no `SretDecl`, yet its body still stores through
/// `faber_sret_entry`/`faber_sret_is_borrowed`. The typedef/helper block must
/// therefore be emitted whenever any function has an sret, not only when a
/// declaration was pushed.
#[test]
fn static_function_returning_flat_scalar_class_compiles_on_c() {
    let source = "\
class Point {
    mut i32 x
    mut i32 y
}

fn pass_point(Point p) static → Point {
    return p
}

main {
    let Point p ← Point { x = 4, y = 5 }
    let Point q ← pass_point(p)
}";
    let code = emitted(source);
    assert!(
        code.contains("typedef struct { const void *src; void *dst; } faber_sret_entry;"),
        "{code}"
    );
    assert!(code.contains("faber_sret_is_borrowed"), "{code}");
    assert_eq!(run_c(source), "");
}

#[test]
fn static_closure_returning_flat_scalar_class_compiles_on_c() {
    let source = "\
class Point {
    mut i32 x
    mut i32 y
}

main {
    let (Point) static → Point mk ← Point p static → Point ∴ do {
        return p
    }
    let Point q ← mk(Point { x = 4, y = 5 })
}";
    let code = emitted(source);
    assert!(
        code.contains("typedef struct { const void *src; void *dst; } faber_sret_entry;"),
        "{code}"
    );
    assert_eq!(run_c(source), "");
}

#[test]
fn static_function_with_scalar_params_returning_bounded_list_compiles_on_c() {
    let source = "\
fn make_pair(i32 x) static → list<i32, size 2> {
    return [x, x + 1]
}

main {
    let list<i32, size 2> xs ← make_pair(4)
}";
    let code = emitted(source);
    assert!(code.contains("faber_borrow_free"), "{code}");
    assert_eq!(run_c(source), "");
}

#[test]
fn static_copy_with_inherited_flat_scalar_class_emits_sret_entry() {
    use radix_codegen_shared::Codegen;
    use radix_diagnostics::DiagnosticId;
    use radix_module::locale::{LocalePack, workspace_locale_pack_path};
    use radix_module::semantic::{PassConfig, analyze};

    let source = "\
class Point {
    mut int x
    mut int y
}
class Box {
    let Point point
    let int tag
}
fn copied_value(Box original) static → int {
    let Box changed ← Box { tag = 8 } from original
    return changed.point.x + changed.point.y + changed.tag
}
main {
    let Point p ← Point { x = 4, y = 5 }
    let Box original ← Box { point = p, tag = 1 }
    assert copied_value(original) ≡ 17
}";
    // Semantic analysis rejects static class construction; exercise the C pass with
    // its unmodified typed HIR and settled static facts, as for the refusal test.
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let parsed = radix_module::parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut interner = parsed.interner;
    let analyzed = analyze(&parsed.program.unwrap(), &PassConfig::base(), &mut interner);
    assert_eq!(
        analyzed
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>(),
        [Some(DiagnosticId::StaticAllocationForbidden)]
    );
    let hir = analyzed.hir.unwrap();
    let mut emitter = CCodegen::new(&hir, &interner);
    emitter.set_static_functions(settled_static_defs(&hir, &analyzed.callable_discipline));
    let code = emitter
        .generate(&hir, &analyzed.types, &interner)
        .unwrap()
        .code;
    assert!(
        code.contains("typedef struct { const void *src; void *dst; } faber_sret_entry;"),
        "{code}"
    );
    assert!(
        code.contains("faber_sret_entry faber_entries[1 + sizeof(g_Point)]"),
        "{code}"
    );
    assert_eq!(crate::test_support::run_c_code(&code), "");
}
