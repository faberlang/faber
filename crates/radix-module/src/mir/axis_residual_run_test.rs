//! Need, residual axis reduction: `mean` over an integer-element
//! tensor returns `fractus` like the scalar `.mean()`. The reduction sums
//! exactly in the element family and converts the summed tensor to `fractus`
//! (the ordinary tensor element `↦`) before dividing by the literal extent.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};
#[cfg(feature = "interpreter")]
use crate::mir::{BufferHost, run_source};

/// `grid = [[1, 2, 3], [4, 5, 6]]` (shape [2, 3]); the caller appends the
/// statements under test and the closing brace.
const GRID: &str = r#"+++
locale = "en"
+++
main {
    let list<i32> flat ← [1, 2, 3, 4, 5, 6]
    let ti32[2, 3] grid ← flat ↦ ti32[2, 3]
"#;

#[cfg(feature = "interpreter")]
fn ok(body: &str) -> Vec<String> {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let source = format!("{GRID}{body}\n}}\n");
    let mut host = BufferHost::default();
    match run_source(&session, "axis.fab", &source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(other) => panic!("{body}: {other:?}"),
    }
}

/// The `tf32` grid of `corpus/reference/method/tensor/axis-builtins.fab`, without the
/// enclosing `main`.
#[cfg(feature = "interpreter")]
const TF32_GRID: &str = r#"    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, 3] grid ← flat ↦ tf32[2, 3]
"#;

/// Run the exemplar `tf32` grid with `module` before `main` and `body` inside
/// it.
#[cfg(feature = "interpreter")]
fn ok_tf32(module: &str, body: &str) -> Vec<String> {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let source = format!("+++\nlocale = \"en\"\n+++\n{module}main {{\n{TF32_GRID}{body}\n}}\n");
    let mut host = BufferHost::default();
    match run_source(&session, "axis.fab", &source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(other) => panic!("{body}: {other:?}"),
    }
}

fn diagnostic_ids(body: &str) -> Vec<crate::diagnostics::DiagnosticId> {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let source = format!("{GRID}{body}\n}}\n");
    let result = compile(&session, "axis.fab", &source, ModuleCompileRequest::default());
    result
        .diagnostics
        .iter()
        .filter_map(|diag| diag.diagnostic_id)
        .collect()
}

#[test]
fn integer_axis_mean_accepts_the_tf64_result_and_refuses_ti32() {
    use crate::diagnostics::DiagnosticId;

    #[cfg(feature = "interpreter")]
    assert_eq!(ok("    let tf64[2] means ← grid.mean(axis 1)\n    print means[0]"), ["2.0"]);
    let rejected = diagnostic_ids("    let ti32[2] means ← grid.mean(axis 1)");
    assert!(
        rejected.contains(&DiagnosticId::InitializerAnnotationMismatch),
        "an integer result slot must fail the ordinary store mismatch: {rejected:?}"
    );
    assert!(
        !rejected.contains(&DiagnosticId::AxisReductionMeanRequiresFloat),
        "integer mean must not raise the non-float element refusal: {rejected:?}"
    );
}

// Need, residual item 2: the axis may be a named compile-time
// constant (`let int K ← 1`), a literal, or a compile-time parameter; a
// run-time variable stays the named refusal.

#[cfg(feature = "interpreter")]
#[test]
fn named_const_axis_matches_the_literal_axis() {
    let named = ok_tf32(
        "",
        "    const int K = 1\n    let tf32[2] rows ← grid.sum(axis K)\n    print rows[0]\n    print rows[1]",
    );
    let literal = ok_tf32(
        "",
        "    let tf32[2] rows ← grid.sum(axis 1)\n    print rows[0]\n    print rows[1]",
    );
    assert_eq!(named, ["6.0", "15.0"]);
    assert_eq!(named, literal);
}

#[cfg(feature = "interpreter")]
#[test]
fn extrema_methods_reduce_over_an_axis_with_numeric_identities() {
    assert_eq!(
        ok_tf32(
            "",
            "    let tf32[2] highs ← grid.max(axis 1)\n\
             let tf32[2] lows ← grid.min(axis 1)\n\
             let f32 whole_high ← grid.max()\n\
             let f32 whole_low ← grid.min()\n\
             print highs[0]\n\
             print highs[1]\n\
             print lows[0]\n\
             print lows[1]\n\
             print whole_high\n\
             print whole_low",
        ),
        ["3.0", "6.0", "1.0", "4.0", "6.0", "1.0"]
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn whole_tensor_integer_extrema_are_exact_and_typed() {
    let source = r#"+++
locale = "en"
+++
fn pass(int value) → int {
    return value + 1
}
main {
    let tensor<int, [2]> xs ← [9007199254740992, 9007199254740993] ↦ tensor<int, [2]>
    let int high ← xs.max()
    let int low ← xs.min()
    print pass(high)
    print low
    let tensor<u64, [2]> us ← [9007199254740992, 9007199254740993] ↦ tensor<u64, [2]>
    let u64 uhigh ← us.max()
    let u64 ulow ← us.min()
    print uhigh
    print ulow
}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let mut host = BufferHost::default();
    run_source(&session, "integer-extrema.fab", source, &mut host).unwrap();
    assert_eq!(
        host.stdout_lines,
        [
            "9007199254740994",
            "9007199254740992",
            "9007199254740993",
            "9007199254740992"
        ]
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn integer_extrema_methods_use_width_specific_axis_identities() {
    assert_eq!(
        ok("    let ti32[2] highs ← grid.max(axis 1)\n\
             let ti32[2] lows ← grid.min(axis 1)\n\
             print highs[0]\n\
             print highs[1]\n\
             print lows[0]\n\
             print lows[1]",),
        ["3", "6", "1", "4"]
    );
}

#[test]
fn parenthesized_and_negative_axes_are_handled_at_the_call_site() {
    use crate::diagnostics::DiagnosticId;

    #[cfg(feature = "interpreter")]
    assert_eq!(
        ok_tf32("", "    let tf32[2] rows ← grid.sum(axis (0 + 1))\n    print rows[0]",),
        ["6.0"]
    );
    let rejected = diagnostic_ids("    let tf32[2] rows ← grid.sum(axis -1)");
    assert!(
        rejected.contains(&DiagnosticId::AxisReductionOutOfRange),
        "negative axes should use the named call-site diagnostic: {rejected:?}"
    );
    assert!(
        !rejected.contains(&DiagnosticId::InitializerAnnotationMismatch),
        "the refused expression must not cascade into an initializer mismatch: {rejected:?}"
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn module_level_const_axis_is_admitted() {
    assert_eq!(
        ok_tf32(
            "const int K = 1\n",
            "    let tf32[2] rows ← grid.sum(axis K)\n    print rows[0]\n    print rows[1]"
        ),
        ["6.0", "15.0"]
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn runtime_shaped_sum_uses_each_callers_extents() {
    assert_eq!(
        ok_tf32(
            r#"fn print_row_sums(tensor<f32, [_, _]> values) → void {
    print values.sum(axis 1)
}
fn print_row_means(tensor<f32, [_, _]> values) → void {
    print values.mean(axis 1)
}
fn print_integer_row_means(tensor<i32, [_, _]> values) → void {
    print values.mean(axis 1)
}
"#,
            "    let list<f32> values ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n\
    let tensor<f32, [2, 3]> first ← values ↦ tensor<f32, [2, 3]>\n\
    print_row_sums(first)\n\
    print_row_means(first)\n\
    let list<i32> integer_values ← [1, 2, 3, 4, 5, 6]\n\
    let tensor<i32, [2, 3]> integer_grid ← integer_values ↦ tensor<i32, [2, 3]>\n\
    print_integer_row_means(integer_grid)\n\
    let list<f32> none ← []\n\
    let tensor<f32, [0, 5]> empty ← none ↦ tensor<f32, [0, 5]>\n\
    print_row_sums(empty)\n\
    print_row_means(empty)",
        ),
        ["[6.0, 15.0]", "[2.0, 5.0]", "[2.0, 5.0]", "[]", "[]"]
    );
}
